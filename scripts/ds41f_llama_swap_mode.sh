#!/bin/bash
# ds41f_llama_swap_mode.sh — atomically switch a single canonical DeepSeek-V4.1-Flash
# llama-swap model ID across three deployment slots without changing caller configs:
#   full  / tp2   (2x GPU 0,1 full VRAM ~95 GiB/GPU — resident gb202-tp2)
#   small / split (2x GPU 0,1 <=47 GiB/GPU — pooled gb202-tp2-pool, leaves ~48+ GiB/GPU free for a second TP2 workload)
#   solo  / tp1   (1x GPU 1 only ~95 GiB, GPU 0 free — pooled gb202-tp1-pool)
#
# Usage:
#   ds41f_llama_swap_mode.sh status
#   ds41f_llama_swap_mode.sh toggle [--no-warm] [--force]   # flip between full (tp2) and small (split)
#   ds41f_llama_swap_mode.sh small  [--no-warm] [--force]   # activate 2-GPU <=47 GiB/GPU sharded pool
#   ds41f_llama_swap_mode.sh full   [--no-warm] [--force]   # activate 2-GPU full-VRAM resident TP2
#   ds41f_llama_swap_mode.sh solo   [--no-warm] [--force]   # activate 1-GPU (GPU 1 only) pooled TP1
#
# Required llama-swap config.yaml markers on the three slots:
#   - Model key line:     `  "deepseek-v4.1-flash": # DS41F-SWAP <mode>` (active)
#                         `  "deepseek-v4.1-flash-<mode>": # DS41F-SWAP <mode>` (parked)
#   - Aliases header:     `    aliases: # DS41F-ALIASES <mode>`
#   - Filter header:      `      setParamsByID: # DS41F-FILTERS <mode>`
#   where <mode> is one of `tp2`, `split`, `tp1`.
#
# Reference half-VRAM `split` slot flags for Flare 0.8.0 (gb202-tp2-pool on 2x 96 GiB SM120, 122 GiB RAM):
#   # Optional symmetrical dual-NVMe striping (avoids 2-rank O_DIRECT contention on 1 SSD; Flare rejects symlinks):
#   #   bind-mount /path/to/second-nvme/shard-01/extents-experts-seg-000..039.safetensors
#   #     -> /model/weights/shard-01/extents-experts-seg-000..039.safetensors:ro
#   #   bind-mount /path/to/second-nvme/shard-00/engram-{0,1}-weights.safetensors
#   #     -> /model/weights/shard-00/engram-{0,1}-weights.safetensors:ro
#   flare run /path/to/core/model.safetensors \
#     --deployment gb202-tp2-pool --gpus 0,1 --host 0.0.0.0 --port 8000 \
#     --served-model-name DeepSeek-V4.1-Flash \
#     --max-concurrency 16 --mtp-draft-tokens 7 --scheduler-policy balanced \
#     --memory-limit 47G --pool-vram 30G --pool-ram 42G \
#     --embedding-table-storage disk --embedding-table-cache-size 8G \
#     --embedding-table-workers 4 \
#     --prefix-cache-memory 4G --kv-cache-limit memory --kv-cache-extend off
set -euo pipefail

CFG=${CFG:-/etc/llama-swap/config.yaml}
URL=${URL:-http://127.0.0.1:8080}
LLAMA_SWAP_BIN=${LLAMA_SWAP_BIN:-$(command -v llama-swap 2>/dev/null || echo /usr/local/bin/llama-swap)}
SERVICE_NAME=${SERVICE_NAME:-llama-swap.service}
PY=${PY:-}                  # python3 with PyYAML; auto-detected below if unset
NO_RELOAD=${NO_RELOAD:-0}   # 1 = edit + validate only (dry test on a copied CFG), no SIGHUP/warm
NO_WARM=${NO_WARM:-0}       # 1 = reload config without firing background warm request
FORCE=${FORCE:-0}           # 1 = skip external GPU VRAM pre-flight check

CTR_TP2=${CTR_TP2:-flare-ds41f-warmind-v41}
CTR_SPLIT=${CTR_SPLIT:-flare-ds41f-tp2-split}
CTR_TP1=${CTR_TP1:-flare-ds41f-tp1-solo}

if [ -z "${PY:-}" ]; then
  for cand in /usr/bin/python3 "$(command -v python3 2>/dev/null || true)"; do
    [ -n "$cand" ] && [ -x "$cand" ] && "$cand" -c 'import yaml' 2>/dev/null && { PY=$cand; break; }
  done
  [ -n "${PY:-}" ] || { echo "ERROR: no python3 with PyYAML found" >&2; exit 3; }
fi

owner() {
  if grep -qE '^  "deepseek-v4\.1-flash":\s*# DS41F-SWAP tp2$' "$CFG"; then
    echo tp2
  elif grep -qE '^  "deepseek-v4\.1-flash":\s*# DS41F-SWAP split$' "$CFG"; then
    echo split
  elif grep -qE '^  "deepseek-v4\.1-flash":\s*# DS41F-SWAP tp1$' "$CFG"; then
    echo tp1
  else
    echo none
  fi
}

owner_label() {
  case "$1" in
    tp2)   echo "full / tp2 (2x GPU 0,1 ~95 GiB/GPU — resident gb202-tp2)" ;;
    split) echo "small / split (2x GPU 0,1 <=47 GiB/GPU — pooled gb202-tp2-pool)" ;;
    tp1)   echo "solo / tp1 (1x GPU 1 only ~95 GiB, GPU 0 free — pooled gb202-tp1-pool)" ;;
    *)     echo "none" ;;
  esac
}

container_for_mode() {
  case "$1" in
    tp2)   echo "$CTR_TP2" ;;
    split) echo "$CTR_SPLIT" ;;
    tp1)   echo "$CTR_TP1" ;;
    *)     echo "" ;;
  esac
}

status() {
  local cur; cur=$(owner)
  echo "config: \"deepseek-v4.1-flash\" -> $(owner_label "$cur")"
  echo -n "loaded: "
  curl -fsS -m 5 "$URL/running" | "$PY" -c '
import sys, json
r = json.load(sys.stdin).get("running") or []
print(", ".join("%s (%s)" % (m["model"], m["state"]) for m in r) or "nothing")
' 2>/dev/null || echo "proxy unreachable"

  local cids; cids=$(docker ps -q --filter name='^flare-ds41f-' 2>/dev/null || true)
  if [ -n "$cids" ]; then
    for cid in $cids; do
      echo -n "container: "
      docker inspect "$cid" | "$PY" -c '
import sys, json
c = json.load(sys.stdin)[0]
name = c["Name"].lstrip("/")
st = c["State"]["Status"]
since = c["State"]["StartedAt"]
mounts = [m["Source"] for m in c.get("Mounts", []) if m.get("Destination") == "/model"]
model_src = mounts[0] if mounts else "unknown"
reqs = c.get("HostConfig", {}).get("DeviceRequests") or []
gpus = []
for r in reqs:
    if r.get("DeviceIDs"):
        gpus.extend(r["DeviceIDs"])
    elif r.get("Count") == -1:
        gpus.append("all")
gpu_str = ",".join(gpus) if gpus else "none"
print("%s %s since %s — gpus=%s — weights %s" % (name, st, since, gpu_str, model_src))
'
    done
  else
    echo "container: none running"
  fi

  if command -v nvidia-smi >/dev/null 2>&1; then
    echo "gpus:"
    nvidia-smi --query-gpu=index,name,memory.used,memory.free --format=csv,noheader | sed 's/^/  GPU /'
  fi
}

check_gpus_for_mode() {
  local want=$1
  command -v nvidia-smi >/dev/null 2>&1 || return 0

  local ds41f_pids=""
  local cids; cids=$(docker ps -q --filter name='^flare-ds41f-' 2>/dev/null || true)
  if [ -n "$cids" ]; then
    for cid in $cids; do
      local cpids
      cpids=$(docker top "$cid" -eo pid 2>/dev/null | tail -n +2 | tr -d ' ' || true)
      ds41f_pids="$ds41f_pids $cpids"
    done
  fi

  "$PY" - "$want" "$ds41f_pids" <<'EOF'
import subprocess, sys

want = sys.argv[1]
ds41f_pids = set(p for p in sys.argv[2].split() if p.isdigit())

gpu_out = subprocess.check_output(
    ["nvidia-smi", "--query-gpu=index,uuid,memory.used,memory.total", "--format=csv,noheader,nounits"],
    text=True,
)
gpus = {}
uuid_to_idx = {}
for line in gpu_out.strip().splitlines():
    if not line.strip():
        continue
    idx_s, uuid, used_s, total_s = [x.strip() for x in line.split(",")]
    idx = int(idx_s)
    gpus[idx] = {"uuid": uuid, "used": int(used_s), "total": int(total_s), "ds41f_used": 0, "ext_apps": []}
    uuid_to_idx[uuid] = idx

try:
    app_out = subprocess.check_output(
        ["nvidia-smi", "--query-compute-apps=gpu_uuid,pid,process_name,used_memory", "--format=csv,noheader,nounits"],
        text=True,
    )
except subprocess.CalledProcessError:
    app_out = ""

for line in app_out.strip().splitlines():
    if not line.strip():
        continue
    parts = [x.strip() for x in line.split(",")]
    if len(parts) < 4:
        continue
    uuid, pid, proc, mem_s = parts[0], parts[1], parts[2], parts[3]
    idx = uuid_to_idx.get(uuid)
    if idx is None:
        continue
    mem = int(mem_s) if mem_s.isdigit() else 0
    if pid in ds41f_pids:
        gpus[idx]["ds41f_used"] += mem
    else:
        gpus[idx]["ext_apps"].append((pid, proc, mem))

errors = []
for idx, info in sorted(gpus.items()):
    ext_used = max(0, info["used"] - info["ds41f_used"])
    avail_after_ds41f = info["total"] - ext_used
    if want == "tp2":
        if ext_used > 2048:
            errors.append((idx, f"GPU {idx} has {ext_used} MiB external VRAM in use; free it before switching to full (tp2), or pass --force", info["ext_apps"]))
    elif want == "split":
        if avail_after_ds41f < 48640:
            errors.append((idx, f"GPU {idx} has {ext_used} MiB external VRAM in use (only {avail_after_ds41f} MiB left < 48640 MiB needed for small/split), or pass --force", info["ext_apps"]))
    elif want == "tp1":
        if idx == 1 and ext_used > 2048:
            errors.append((idx, f"GPU 1 has {ext_used} MiB external VRAM in use; free GPU 1 before switching to solo (tp1), or pass --force", info["ext_apps"]))

if errors:
    for idx, msg, apps in errors:
        print(f"ERROR: {msg}", file=sys.stderr)
        if apps:
            print(f"GPU {idx} external processes:", file=sys.stderr)
            for pid, proc, mem in apps:
                print(f"  pid={pid} {proc} ({mem} MiB)", file=sys.stderr)
    sys.exit(4)
EOF
}

flip() {
  local want=$1
  local cur; cur=$(owner)
  if [ "$cur" = none ]; then
    echo "ERROR: no '# DS41F-SWAP' marked deepseek-v4.1-flash key in $CFG" >&2
    exit 2
  fi
  if [ "$cur" = "$want" ]; then
    echo "already $want — nothing to do"
    status
    exit 0
  fi

  if [ "$NO_RELOAD" != 1 ] && [ "$FORCE" != 1 ]; then
    check_gpus_for_mode "$want"
  fi

  local bak="$CFG.bak-ds41f-swap-$(date +%Y%m%d-%H%M%S)"
  cp -p "$CFG" "$bak"

  local tmp="$CFG.tmp.$$"
  trap 'rm -f "${tmp:-}"' EXIT

  "$PY" - "$CFG" "$tmp" "$want" <<'EOF'
import re, sys, yaml

cfg, tmp, want = sys.argv[1], sys.argv[2], sys.argv[3]
ALL_MODES = ("tp2", "split", "tp1")
assert want in ALL_MODES, f"unknown mode: {want}"
others = [m for m in ALL_MODES if m != want]

s = open(cfg, encoding="utf-8").read()

active_aliases = (
    '      - "deepseek-v4.1-flash-nothink"\n'
    '      - "deepseek-v4.1-flash-warmind"\n'
    '      - "warmind"\n'
)
active_filters = (
    '        "deepseek-v4.1-flash":\n'
    '          "reasoning_effort?": "max"\n'
    '        "deepseek-v4.1-flash-nothink":\n'
    '          chat_template_kwargs:\n'
    '            enable_thinking: false\n'
    '        "deepseek-v4.1-flash-warmind":\n'
    '          "reasoning_effort?": "max"\n'
    '          core_parameters:\n'
    '            steering_scale: 1.0\n'
    '        "warmind":\n'
    '          "reasoning_effort?": "max"\n'
    '          core_parameters:\n'
    '            steering_scale: 1.0\n'
)

for mode in ALL_MODES:
    key_re = rf'^  "deepseek-v4\.1-flash(?:-(?:tp1|tp2|split))?":(\s*# DS41F-SWAP {mode})$'
    alias_re = rf'^(    aliases:\s*# DS41F-ALIASES {mode}\n)(?:      - "[^"]+"\n)+'
    filter_re = rf'^(      setParamsByID:\s*# DS41F-FILTERS {mode}\n)(?:        "[^"]+":\n(?:          .*\n)+)+'

    if mode == want:
        key_repl = r'  "deepseek-v4.1-flash":\1'
        alias_repl = r'\1' + active_aliases
        filter_repl = r'\1' + active_filters
    else:
        key_repl = rf'  "deepseek-v4.1-flash-{mode}":\1'
        parked_aliases = (
            f'      - "deepseek-v4.1-flash-{mode}-nothink"\n'
            f'      - "deepseek-v4.1-flash-{mode}-warmind"\n'
        )
        parked_filters = (
            f'        "deepseek-v4.1-flash-{mode}":\n'
            '          "reasoning_effort?": "max"\n'
            f'        "deepseek-v4.1-flash-{mode}-nothink":\n'
            '          chat_template_kwargs:\n'
            '            enable_thinking: false\n'
            f'        "deepseek-v4.1-flash-{mode}-warmind":\n'
            '          "reasoning_effort?": "max"\n'
            '          core_parameters:\n'
            '            steering_scale: 1.0\n'
        )
        alias_repl = r'\1' + parked_aliases
        filter_repl = r'\1' + parked_filters

    s, nk = re.subn(key_re, key_repl, s, flags=re.M)
    s, na = re.subn(alias_re, alias_repl, s, flags=re.M)
    s, nf = re.subn(filter_re, filter_repl, s, flags=re.M)
    assert nk == 1, f"unexpected DS41F-SWAP marker count for {mode}: {nk}"
    assert na == 1, f"unexpected DS41F-ALIASES marker count for {mode}: {na}"
    assert nf == 1, f"unexpected DS41F-FILTERS marker count for {mode}: {nf}"

doc = yaml.safe_load(s)
assert isinstance(doc, dict) and "models" in doc, "missing top-level models"
models = doc["models"]
assert "deepseek-v4.1-flash" in models, "missing active deepseek-v4.1-flash key"
assert f"deepseek-v4.1-flash-{want}" not in models, f"unexpected leftover deepseek-v4.1-flash-{want} key"
assert models["deepseek-v4.1-flash"].get("aliases") == [
    "deepseek-v4.1-flash-nothink",
    "deepseek-v4.1-flash-warmind",
    "warmind",
], "active aliases mismatch"
for other in others:
    assert f"deepseek-v4.1-flash-{other}" in models, f"missing parked deepseek-v4.1-flash-{other} key"
    assert models[f"deepseek-v4.1-flash-{other}"].get("aliases") == [
        f"deepseek-v4.1-flash-{other}-nothink",
        f"deepseek-v4.1-flash-{other}-warmind",
    ], f"parked aliases mismatch for {other}"

seen = {}
for mkey, mval in models.items():
    assert mkey not in seen, f"duplicate model id: {mkey}"
    seen[mkey] = mkey
    for alias in (mval or {}).get("aliases") or []:
        assert alias not in seen, f"duplicate alias {alias!r} (in {mkey} and {seen[alias]})"
        seen[alias] = mkey
for mkey, mval in models.items():
    for fid in ((mval or {}).get("filters") or {}).get("setParamsByID") or {}:
        assert fid not in seen or seen[fid] == mkey, (
            f"duplicate setParamsByID id {fid!r} (in {mkey} and {seen[fid]})"
        )
        seen[fid] = mkey

with open(tmp, "w", encoding="utf-8") as fh:
    fh.write(s)

inactive_str = ", ".join(f"deepseek-v4.1-flash-{o}" for o in others)
print(f'config: deepseek-v4.1-flash -> {want}  (inactive: {inactive_str})')
EOF

  if [ -x "$LLAMA_SWAP_BIN" ]; then
    "$LLAMA_SWAP_BIN" -validate -config "$tmp"
  fi

  chmod --reference="$CFG" "$tmp"
  mv "$tmp" "$CFG"
  trap - EXIT
  echo "backup: $bak"

  if [ "$NO_RELOAD" = 1 ]; then
    echo "NO_RELOAD=1: skipping SIGHUP + warm"
    return 0
  fi

  local main since
  main=$(systemctl show "$SERVICE_NAME" -p MainPID --value)
  if [ -z "$main" ] || [ "$main" = 0 ]; then
    echo "ERROR: $SERVICE_NAME is not running (MainPID=$main)" >&2
    exit 5
  fi
  since=$(date '+%Y-%m-%d %H:%M:%S')
  kill -HUP "$main"

  local reloaded=0
  local reload_err=0
  local jout
  for _ in $(seq 1 60); do
    jout=$(journalctl -u "$SERVICE_NAME" --since "$since" --no-pager 2>/dev/null || true)
    if printf '%s\n' "$jout" | grep -qE 'failed to reload config|failed to build new server'; then
      reload_err=1
      break
    fi
    if printf '%s\n' "$jout" | grep -q 'configuration reloaded'; then
      reloaded=1
      break
    fi
    sleep 1
  done
  journalctl -u "$SERVICE_NAME" --since "$since" --no-pager | grep -E 'SIGHUP|reload|failed to build new server' | tail -5 || true
  if [ "$reload_err" = 1 ] || [ "$reloaded" != 1 ]; then
    echo "ERROR: llama-swap config reload failed or timed out — aborting before stopping containers or warming (restore backup if needed: $bak)" >&2
    exit 6
  fi
  if [ "$(systemctl show "$SERVICE_NAME" -p MainPID --value)" != "$main" ]; then
    echo "WARN: MainPID changed (service restarted?)" >&2
  fi

  local m old_ctr
  for m in tp2 split tp1; do
    [ "$m" = "$want" ] && continue
    old_ctr=$(container_for_mode "$m")
    if [ -n "$old_ctr" ] && [ -n "$(docker ps -q --filter "name=^${old_ctr}$" 2>/dev/null || true)" ]; then
      echo "stopping lingering container: $old_ctr"
      docker stop "$old_ctr" >/dev/null || true
    fi
  done

  if curl -fsS -m 5 "$URL/v1/models" | grep -q '"deepseek-v4.1-flash"'; then
    echo 'proxy lists "deepseek-v4.1-flash": yes'
  else
    echo 'WARN: "deepseek-v4.1-flash" missing from /v1/models' >&2
  fi

  if [ "$NO_WARM" = 1 ]; then
    echo "NO_WARM=1: skipping background warm request"
    return 0
  fi

  if command -v setsid >/dev/null 2>&1; then
    setsid -f curl -s -m 1800 -o /dev/null "$URL/upstream/deepseek-v4.1-flash/health" </dev/null >/dev/null 2>&1
  else
    nohup curl -s -m 1800 -o /dev/null "$URL/upstream/deepseek-v4.1-flash/health" </dev/null >/dev/null 2>&1 &
  fi
  echo "warm request sent — boot in progress; check with: ds41f-mode status"
}

toggle_mode() {
  local cur; cur=$(owner)
  if [ "$cur" = none ]; then
    echo "ERROR: no '# DS41F-SWAP' marked deepseek-v4.1-flash key in $CFG" >&2
    exit 2
  elif [ "$cur" = tp2 ]; then
    echo "toggling: full (tp2) -> small (split)"
    flip split
  else
    echo "toggling: ${cur} -> full (tp2)"
    flip tp2
  fi
}

usage() {
  echo "usage: $0 [status|toggle|small|full|solo] [--no-warm] [--force]" >&2
}

cmd="${1:-status}"
if [ $# -gt 0 ]; then
  shift
fi

while [ $# -gt 0 ]; do
  case "$1" in
    --no-warm) NO_WARM=1 ;;
    --force)   FORCE=1 ;;
    *)         usage; exit 1 ;;
  esac
  shift
done

case "$cmd" in
  status|st)                                   status ;;
  toggle|swap|flip)                            toggle_mode ;;
  small|split|shared|tp2-pool|tp2pool|half|co) flip split ;;
  full|tp2|2gpu)                               flip tp2 ;;
  solo|tp1|1gpu)                               flip tp1 ;;
  *)                                           usage; exit 1 ;;
esac
