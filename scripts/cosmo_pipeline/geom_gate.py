#!/usr/bin/env python
"""Combined geometry gate. Usage: python geom_gate.py PID FILE.xyz [...]
Runs check_identity.py (SMILES/formula/atoms vs frozen master table) and check_chair.py
(both rings 4C1). Exit 0 only if every file passes both. Paths independent of cwd."""
import sys, os, subprocess
HERE = os.path.dirname(os.path.abspath(__file__))
if len(sys.argv) < 3: sys.exit(__doc__)
pid, files = sys.argv[1], sys.argv[2:]
rc = 0
for tool, args in (("check_identity.py", [pid] + files), ("check_chair.py", files)):
    p = subprocess.run([sys.executable, f"{HERE}/{tool}"] + args, capture_output=True, text=True)
    print(f"--- {tool}: exit {p.returncode}")
    print(p.stdout.rstrip()); 
    if p.stderr.strip(): print(p.stderr.rstrip())
    rc |= p.returncode
print("GEOM GATE:", "PASS" if rc == 0 else "FAIL"); sys.exit(1 if rc else 0)
