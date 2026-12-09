#!/usr/bin/env bash
set -euo pipefail

bundle="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
revision=658b6ee46470b73f3e0e04e57fc9fb7031fd7daa
repo_root="$(cd -- "$bundle/.." && pwd)"
default_hf="$repo_root/.hf_cache"
[[ -d /hy-tmp/rlvr-cache ]] && default_hf=/hy-tmp/rlvr-cache
cache="${HF_HUB_CACHE:-${HF_HOME:-$default_hf}/hub}"
snapshot="$cache/models--Qwen--Qwen3-1.7B-Base/snapshots/$revision"
weight="$snapshot/model.safetensors"
partial="$weight.part"
weight_hash=6df85b39330e5a425ee36253d0f894e4387e4f0a15b9c53cb467d668e6b3a841

verify_weight() {
  printf '%s  %s\n' "$weight_hash" "$1" | sha256sum --check --status
}

mkdir -p "$snapshot"
if ! { [ -f "$weight" ] && verify_weight "$weight"; }; then
  if [ "$#" -gt 0 ]; then
    verify_weight "$1" || { echo "Incorrect model.safetensors SHA-256" >&2; exit 1; }
    cp -- "$1" "$partial"
  else
    url='https://modelscope.cn/models/Qwen/Qwen3-1.7B-Base/resolve/master/model.safetensors'
    curl --noproxy '*' --fail --location --connect-timeout 15 \
      --continue-at - --output "$partial" "$url"
  fi
  verify_weight "$partial" || { echo "Incorrect model.safetensors SHA-256: $partial" >&2; exit 1; }
  mv -f -- "$partial" "$weight"
fi

cp -- "$bundle/metadata/"*.json "$snapshot/"
(cd "$snapshot" && sha256sum --check "$bundle/SHA256SUMS")
printf 'Pinned model ready at %s\n' "$snapshot"
