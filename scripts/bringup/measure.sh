#!/usr/bin/env bash
# Run one bring-up job and record its wall time, peak VRAM and peak RAM.
#
#   scripts/bringup/measure.sh <label> <command...>
#
# VRAM is the whole card (`nvidia-smi memory.used`), sampled every $INTERVAL seconds
# (default 2; use 0.2 for short peaks). RAM is the cgroup's resident memory (cgroup v1
# `memory.stat` total_rss, or cgroup v2 `memory.current`), the figure the RAM cap applies to.
# GB = MiB / 1000 for VRAM, as in every BRINGUP_LOG.md entry, so the peaks compare.
# The command's output goes to $OUT_DIR/<label>.out (default ~/bringup_inputs/runs), and a one-line
# summary goes to stdout and to $OUT_DIR/<label>.summary. The script refuses to start unless the card is idle
# (< 300 MiB used) and ports 8000, 8188 and 8080 are free, because the measurements assume one GPU job at a time.
set -u
[ $# -ge 2 ] || { echo "usage: $0 <label> <command...>" >&2; exit 2; }
label=$1; shift
INTERVAL=${INTERVAL:-2}
OUT_DIR=${OUT_DIR:-$HOME/bringup_inputs/runs}
mkdir -p "$OUT_DIR"

used=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | head -1)
if [ "${used:-0}" -ge 300 ]; then echo "measure: the card is busy (${used} MiB used); not starting" >&2; exit 3; fi
if ss -ltn 2>/dev/null | grep -qE ':(8000|8188|8080) '; then
  echo "measure: a port among 8000/8188/8080 is in use; not starting" >&2; exit 3
fi

rss_bytes() {
  if [ -r /sys/fs/cgroup/memory/memory.stat ]; then
    awk '$1=="total_rss"{print $2}' /sys/fs/cgroup/memory/memory.stat
  elif [ -r /sys/fs/cgroup/memory.current ]; then
    cat /sys/fs/cgroup/memory.current
  else
    echo 0
  fi
}

peak_file=$(mktemp)
echo "0 $(rss_bytes)" > "$peak_file"
(
  pv=0; pr=0
  while :; do
    v=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | head -1)
    r=$(rss_bytes)
    [ "${v:-0}" -gt "$pv" ] && pv=$v
    [ "${r:-0}" -gt "$pr" ] && pr=$r
    echo "$pv $pr" > "$peak_file"
    sleep "$INTERVAL"
  done
) &
sampler=$!

t0=$(date +%s)
"$@" > "$OUT_DIR/$label.out" 2>&1
rc=$?
t1=$(date +%s)
sleep "$INTERVAL"
kill "$sampler" 2>/dev/null; wait "$sampler" 2>/dev/null
read -r pv pr < "$peak_file"; rm -f "$peak_file"

summary=$(awk -v l="$label" -v rc="$rc" -v s="$((t1 - t0))" -v v="$pv" -v r="$pr" \
  'BEGIN{printf "%s: exit %d, %d s wall, peak VRAM %.2f GB (card), peak RAM %.1f GB (cgroup rss)", l, rc, s, v/1000, r/1e9}')
echo "$summary" | tee "$OUT_DIR/$label.summary"
exit "$rc"
