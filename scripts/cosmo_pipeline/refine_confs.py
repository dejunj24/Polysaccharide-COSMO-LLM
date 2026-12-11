#!/usr/bin/env python
"""Usage (chi-build, from repo root): python scripts/cosmo_pipeline/refine_confs.py PID
GFN2/ALPB re-opt of polymers/PID/rdkit/pass/*.xyz in water and toluene, de-dup (heavy-atom
RMSD<0.20 A and |dE|<0.20 kcal/mol), post-opt identity+chair gate, stage lowest 3 water + 2 toluene
as polymers/PID/dft/PID_w1..w3, PID_t1..t2. Resumable; refuses if dft/ is non-empty."""
import os, re, subprocess, sys, glob
from concurrent.futures import ThreadPoolExecutor
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
if len(sys.argv) != 2: sys.exit(__doc__)
PID = sys.argv[1]; BASE = os.path.join(ROOT, "polymers", PID); HART = 627.5095
SETS = [("water", 3, "w"), ("toluene", 2, "t")]; RMSD_TOL, DE_TOL = 0.20, 0.20
DFT = f"{BASE}/dft"
if os.path.isdir(DFT) and os.listdir(DFT): sys.exit(f"STOP: {DFT} not empty (move it first)")
env = dict(os.environ, OMP_STACKSIZE="4G", OPENBLAS_NUM_THREADS="1")

def read_xyz(fn):
    L = open(fn).read().splitlines(); n = int(L[0].split()[0])
    return [l.split()[0] for l in L[2:2+n]], np.array([[float(x) for x in l.split()[1:4]] for l in L[2:2+n]])
def rmsd(a, b):
    a = a - a.mean(0); b = b - b.mean(0)
    U, S, Vt = np.linalg.svd(a.T @ b); d = np.sign(np.linalg.det(U @ Vt))
    R = U @ np.diag([1, 1, d]) @ Vt; return float(np.sqrt(((a @ R - b)**2).sum() / len(a)))
def refine(job):
    solv, f = job; name = os.path.basename(f)[:-4]
    d = f"{BASE}/gfn2r/{solv}/{name}"; os.makedirs(d, exist_ok=True); out = f"{d}/xtb.out"
    if not os.path.exists(out) or "GEOMETRY OPTIMIZATION CONVERGED" not in open(out).read():
        open(f"{d}/in.xyz", "w").write(open(f).read())
        with open(out, "w") as fo:
            subprocess.run(["xtb", "in.xyz", "--gfn2", "--opt", "tight", "--alpb", solv, "--parallel", "2"],
                           cwd=d, stdout=fo, stderr=subprocess.STDOUT, env=env)
    txt = open(out).read(); ok = "GEOMETRY OPTIMIZATION CONVERGED" in txt
    m = re.findall(r"TOTAL ENERGY\s+(-?\d+\.\d+)", txt)
    return solv, name, ok, (float(m[-1]) if m else None), f"{d}/xtbopt.xyz"
def gate(f):
    for tool, a in (("check_identity.py", [PID]), ("check_chair.py", [])):
        r = subprocess.run([sys.executable, f"{HERE}/{tool}"] + a + [f], capture_output=True, text=True)
        if r.returncode != 0: return False, tool
    return True, ""

files = sorted(glob.glob(f"{BASE}/rdkit/pass/r*.xyz"))
if not files: sys.exit("STOP: no gate-passing RDKit conformers")
print(f"{PID}: {len(files)} conformers; xtb in {len(SETS)} solvents", flush=True)
with ThreadPoolExecutor(4) as ex: results = list(ex.map(refine, [(s, f) for s, _, _ in SETS for f in files]))
chosen = []
for solv, nsel, pre in SETS:
    res = sorted([(e, n, f) for s, n, ok, e, f in results if s == solv and ok and e is not None])
    print(f"\n=== {PID} {solv}: {len(res)} converged of {len(files)} ===")
    if not res: sys.exit(f"STOP: nothing converged in {solv}")
    e0 = res[0][0]; kept = []
    for e, n, f in res:
        sym, x = read_xyz(f); hv = [i for i, s in enumerate(sym) if s != "H"]
        if not any(rmsd(x[hv], x2[hv]) < RMSD_TOL and abs(e-e2)*HART < DE_TOL for e2, n2, f2, x2 in kept):
            kept.append((e, n, f, x))
    print(f"  {len(kept)} distinct after de-dup"); valid = []; nfail = 0
    for e, n, f, x in kept:
        ok, why = gate(f); rel = (e-e0)*HART
        if ok:
            print(f"  {n} (rel {rel:5.2f}): PASS")
            if len(valid) < nsel: valid.append((e, n, f))
        else: nfail += 1; print(f"  {n} (rel {rel:5.2f}): FAIL ({why})")
    print(f"  {len(valid)} selected, {nfail} failed post-opt")
    if len(valid) < nsel: sys.exit(f"STOP: only {len(valid)} valid {solv} conformers; need {nsel}")
    for i, (e, n, f) in enumerate(valid, 1): chosen.append((f"{PID}_{pre}{i}", f, solv, n, (e-e0)*HART))
os.makedirs(DFT, exist_ok=True)
print("\n=== staging ===")
for name, f, solv, n, rel in chosen:
    open(f"{DFT}/{name}.xyz", "w").write(open(f).read()); print(f"  {name} <- {solv} {n} (rel {rel:.2f})")
print("ALL 5 STAGED in", DFT)
