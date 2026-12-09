#!/usr/bin/env bash
set -euo pipefail

cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.."
mode=${1:-first}
case "$mode" in
  first) reserve_gib=5 ;;
  matrix) reserve_gib=30 ;;
  *) echo 'Usage: bash scripts/run-fresh-p64.sh [first|matrix]' >&2; exit 2 ;;
esac

base="${BASE:-$(pwd)}"
if [[ -z "${HF_HOME:-}" && -d /hy-tmp/rlvr-cache ]]; then
  export HF_HOME=/hy-tmp/rlvr-cache
else
  export HF_HOME="${HF_HOME:-$base/.hf_cache}"
fi
export HF_HUB_CACHE="${HF_HUB_CACHE:-$HF_HOME/hub}"
export HF_HUB_OFFLINE="${HF_HUB_OFFLINE:-1}"
out="${OUT:-$base/runs/formal-p64}"
config="${CONFIG:-configs/test-v100-fp16.json}"
pilot="${PILOT:-$base/runs/pilot-v100-clean-s17}"
warmup43="$out/warmup-s43"
mkdir -p -- "$out"
exec 9>"$out/.launcher.lock"
flock -n 9 || { echo "已有启动脚本正在使用 $out" >&2; exit 1; }

if [[ ! -s data/manifest.json ]]; then
  echo '找不到 data/manifest.json，请解压完整的重跑包。' >&2
  exit 1
fi
python -m rlvr env --out "$out/environment.json"
bash rlvr-qwen3-model-setup/install-model.sh

free_kib=$(df -Pk "$out" | awk 'END {print $4}')
used_kib=$(du -sk "$out" 2>/dev/null | awk '{print $1}')
used_kib=${used_kib:-0}
if (( free_kib + used_kib < reserve_gib * 1024 * 1024 )); then
  echo "${mode} 建议为结果目录留出至少 ${reserve_gib} GiB（当前剩余加已有目录不足）。" >&2
  df -h "$out"
  exit 1
fi

if [[ ! -s "$pilot/metrics/P_0048.json" || ! -s "$pilot/checkpoints/P_0024.pt" ]]; then
  echo "先完成 scripts/run-v100-pilot.sh，再启动正式矩阵。" >&2
  exit 1
fi

train_to() {
  local arm=$1 seed=$2 target=$3 run=$4 step
  shift 4
  printf -v step 'P_%04d' "$target"
  if [[ -s "$run/metrics/$step.json" && -s "$run/checkpoints/$step.pt" ]]; then
    echo "已完成 seed=$seed arm=$arm $step"
    return
  fi
  if [[ -s "$run/run.json" ]]; then
    set -- --resume
  fi
  echo "开始 seed=$seed arm=$arm，目标 $step"
  python -m rlvr --config "$config" train --arm "$arm" --seed "$seed" \
    --until "$target" --out "$run" "$@"
}

train_to ALL 17 64 "$out/s17-ALL" --fork "$pilot"
if [[ "$mode" == first ]]; then
  echo "正式第一组完成：$out/s17-ALL"
  exit 0
fi

train_to ALL 43 24 "$warmup43"
runs=()
for arm in ALL RAND ENT LOWP BASE LAG; do
  train_to "$arm" 17 64 "$out/s17-$arm" --fork "$pilot"
  train_to "$arm" 43 64 "$out/s43-$arm" --fork "$warmup43"
  runs+=("$out/s17-$arm" "$out/s43-$arm")
done

python -m rlvr match-time --until 64 --runs "${runs[@]}" > "$out/equal-time.json.part"
mv -f -- "$out/equal-time.json.part" "$out/equal-time.json"
echo "P64 正式矩阵完成：$out/equal-time.json"
