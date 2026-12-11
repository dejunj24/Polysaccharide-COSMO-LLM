#!/bin/bash
# usage: scripts/cosmo_pipeline/run_orca_all.sh PREFIX [PREFIX...]   e.g. P01 P02 or solv ; skips finished jobs
set -u
base=$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)
MAXPAR=${MAXPAR:-5}
: "${ORCA_DIR:?ORCA_DIR is empty}"
[ -x "$ORCA_DIR/orca" ] || { echo "STOP: $ORCA_DIR/orca not executable"; exit 1; }
export LD_LIBRARY_PATH="$ORCA_DIR${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export base ORCA_DIR
mkdir -p "$base/logs"
run_one () {
  j=$1; cd "$base/orca_runs/$j" || exit 1
  if grep -q "ORCA TERMINATED NORMALLY" "$j.out" 2>/dev/null && [ -s "$j.solute.orcacosmo" ]; then echo "SKIP  $j"; return 0; fi
  s=$(date +%s); "$ORCA_DIR/orca" "$j.inp" > "$j.out" 2>&1; e=$(date +%s)
  if grep -q "ORCA TERMINATED NORMALLY" "$j.out" && [ -s "$j.solute.orcacosmo" ]; then
    echo "OK    $j  $((e-s)) s" | tee -a "$base/logs/orca_timings.txt"
  else echo "FAIL  $j  $((e-s)) s" | tee -a "$base/logs/orca_timings.txt"; fi
}
export -f run_one
cd "$base/orca_runs" || exit 1
[ $# -ge 1 ] || { echo "usage: $0 PREFIX [PREFIX...]"; exit 1; }
for p in "$@"; do ls -d ${p}_* || { echo "STOP: no jobs for $p"; exit 1; }; done | xargs -P "$MAXPAR" -I{} bash -c 'run_one {}'
echo "ALL DONE $(date)"
