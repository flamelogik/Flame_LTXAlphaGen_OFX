#!/usr/bin/env bash
# Decision 82: one real-model run of worker_smoke.py (one-shot worker, fp8) with a weight offload
# mode, sampling the worker every 0.5 s: GPU memory (nvidia-smi per process, CUDA context
# included), host memory (RssAnon: pinned offload buffers and other private memory; RssFile: the
# model file's mmapped pages, reclaimable page cache) and its disk reads
# (/proc/<pid>/io: read_bytes = from storage, rchar = incl. page cache).
#   PY=<LTX venv python> MODELS=<model dir> EMB=<prompt-empty.safetensors> OUT=<results dir> \
#     offload_measure.sh TAG W H N CHUNKS [worker args...]
#   e.g. offload_measure.sh hd-ram 1920 1080 145 0:33,0:73,0:145 --offload ram --sim-vram-gb 12
# MEM_CAP=64G runs the worker in a user systemd scope with that memory limit (page cache
# included, no swap), like a machine with less RAM; needs systemd-run --user (no root).
# Writes $OUT/$TAG.log (timestamped worker lines), $OUT/$TAG.samples.csv, $OUT/$TAG.<chunk>.npy
# (the mattes) and one row in $OUT/summary.csv. Linux only.
set -uo pipefail
: "${PY:?}" "${MODELS:?}" "${EMB:?}" "${OUT:?}"
TAG=$1 W=$2 H=$3 N=$4 CHUNKS=$5
shift 5
HERE=$(cd "$(dirname "$0")" && pwd)
mkdir -p "$OUT"
LOG=$OUT/$TAG.log SAMPLES=$OUT/$TAG.samples.csv
WRAP=()
[ -n "${MEM_CAP:-}" ] && WRAP=(systemd-run --user --scope --quiet -p "MemoryMax=$MEM_CAP" -p MemorySwapMax=0)
echo "t,gpu_mib,anon_gb,file_gb,read_bytes_gb,rchar_gb" >"$SAMPLES"
T0=$(date +%s.%N)
( WORKER_EXTRA="$*" SMOKE_KEEP="$OUT/$TAG" "${WRAP[@]}" "$PY" "$HERE/worker_smoke.py" "$PY" "$MODELS" "$EMB" \
    "$W" "$H" "$N" fp8 "$CHUNKS" 2>&1 |
  while IFS= read -r l; do printf '%.2f %s\n' "$(echo "$(date +%s.%N) - $T0" | bc)" "$l"; done >"$LOG" ) &
RUN=$!
PEAK_GPU=0 PEAK_RSS=0 RB=0 RC=0
while kill -0 $RUN 2>/dev/null; do
  WPID=$(pgrep -f -n "ltx_worker.py --in .*ltxag_smoke_" || true)  # local, never over ssh
  if [ -n "$WPID" ]; then
    G=$(nvidia-smi --query-compute-apps=pid,used_memory --format=csv,noheader,nounits |
        awk -F', ' -v p="$WPID" '$1==p {print $2}')
    G=${G:-0}
    read -r R F < <(awk '/RssAnon/ {a=$2} /RssFile/ {f=$2} END {printf "%.2f %.2f", a/1048576, f/1048576}' \
                     /proc/$WPID/status 2>/dev/null || echo "0 0")
    read -r B C < <(awk '/^read_bytes/ {b=$2} /^rchar/ {c=$2} END {printf "%.2f %.2f", b/2^30, c/2^30}' \
                     /proc/$WPID/io 2>/dev/null || echo "0 0")
    printf '%.1f,%s,%s,%s,%s,%s\n' "$(echo "$(date +%s.%N) - $T0" | bc)" "$G" "$R" "$F" "$B" "$C" >>"$SAMPLES"
    [ "$G" -gt "$PEAK_GPU" ] && PEAK_GPU=$G
    PEAK_RSS=$(echo "if ($R > $PEAK_RSS) $R else $PEAK_RSS" | bc)
    [ -n "$B" ] && RB=$B RC=$C
  fi
  sleep 0.5
done
WALL=$(echo "$(date +%s.%N) - $T0" | bc)
RESULT=$(grep -c " PASS$" "$LOG")
[ -f "$OUT/summary.csv" ] || echo "tag,w,h,n,chunks,args,mem_cap,wall_s,peak_gpu_mib,peak_anon_gb,read_bytes_gb,rchar_gb,pass" >"$OUT/summary.csv"
echo "$TAG,$W,$H,$N,${CHUNKS//,/ },$*,${MEM_CAP:-},$WALL,$PEAK_GPU,$PEAK_RSS,$RB,$RC,$RESULT" >>"$OUT/summary.csv"
echo "$TAG done: wall $WALL s, peak GPU $PEAK_GPU MiB, peak RssAnon $PEAK_RSS GB, read $RB GB (rchar $RC GB), pass=$RESULT"
