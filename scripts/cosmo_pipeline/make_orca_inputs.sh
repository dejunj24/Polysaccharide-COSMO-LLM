#!/bin/bash
# usage: scripts/cosmo_pipeline/make_orca_inputs.sh PID [PID...]   (from repo root)
set -u
base=$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)
NPROCS=${NPROCS:-1}
[ $# -ge 1 ] || { echo "usage: $0 PID [PID...]"; exit 1; }
( cd "$base" && sha256sum -c data/master_smiles_frozen.sha256 >/dev/null ) || { echo "STOP: master hash mismatch"; exit 1; }
for p in "$@"; do
  shopt -s nullglob; fs=("$base/polymers/$p/dft/${p}_"*.xyz); shopt -u nullglob
  [ ${#fs[@]} -eq 5 ] || { echo "STOP: $p has ${#fs[@]} xyz (expected 5)"; exit 1; }
  [ -s "$base/polymers/$p/caps.json" ] || { echo "STOP: $p has no caps.json"; exit 1; }
  out=$( cd "$base" && python scripts/cosmo_pipeline/geom_gate.py "$p" "${fs[@]}" 2>&1 )
  echo "$out" | tail -1 | grep -q "GEOM GATE: PASS" || { echo "STOP: geometry gate failed for $p"; echo "$out" | tail -5; exit 1; }
  for f in "${fs[@]}"; do
    b=$(basename "$f" .xyz); d=$base/orca_runs/$b
    if [ -e "$d/$b.inp" ]; then echo "SKIP (exists) $b"; continue; fi
    mkdir -p "$d"; cp -n "$f" "$d/$b.xyz"
    { echo "!COSMORS(water)"; echo "%maxcore 4000"
      if [ "$NPROCS" -gt 1 ]; then echo "%pal nprocs $NPROCS end"; fi
      echo "* xyzfile 0 1 $b.xyz"; } > "$d/$b.inp"
    echo "made $b"
  done
done
