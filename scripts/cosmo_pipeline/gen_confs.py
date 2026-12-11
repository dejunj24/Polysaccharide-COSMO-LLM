#!/usr/bin/env python
"""Usage (chi-build, from repo root): python scripts/cosmo_pipeline/gen_confs.py PID [NCONF=150]
Embeds NCONF ETKDGv3 conformers (seed 7) of the frozen master SMILES, MMFF-optimizes,
gates every one with check_identity.py + check_chair.py, writes polymers/PID/rdkit/{all,pass}/."""
import sys, os, re, csv, subprocess, hashlib
from rdkit import Chem
from rdkit.Chem import AllChem
HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
if len(sys.argv) < 2: sys.exit(__doc__)
pid = sys.argv[1]; n = int(sys.argv[2]) if len(sys.argv) > 2 else 150
CSV = os.path.join(ROOT, "data", "master_smiles_frozen.csv")
SHA = os.path.join(ROOT, "data", "master_smiles_frozen.sha256")
if os.path.exists(SHA) and open(SHA).read().split()[0] != hashlib.sha256(open(CSV, "rb").read()).hexdigest():
    sys.exit("STOP: master hash mismatch")
rows = {r["pid"]: r for r in csv.DictReader(open(CSV))}
if pid not in rows: sys.exit(f"STOP: {pid} not in master table")
allf, passf = os.path.join(ROOT, "polymers", pid, "rdkit", "all"), os.path.join(ROOT, "polymers", pid, "rdkit", "pass")
if os.path.isdir(passf) and os.listdir(passf): sys.exit(f"STOP: {passf} not empty (move it first)")
os.makedirs(allf, exist_ok=True); os.makedirs(passf, exist_ok=True)
mol = Chem.AddHs(Chem.MolFromSmiles(rows[pid]["smiles"]))
ps = AllChem.ETKDGv3(); ps.randomSeed = 7; ps.numThreads = 0
cids = list(AllChem.EmbedMultipleConfs(mol, n, ps))
AllChem.MMFFOptimizeMoleculeConfs(mol, maxIters=5000, numThreads=0)
files = []
for k, c in enumerate(cids):
    f = f"{allf}/r{k:03d}.xyz"; Chem.MolToXYZFile(mol, f, confId=c); files.append(f)
print(f"{pid}: {len(files)} embedded ({mol.GetNumAtoms()} atoms)", flush=True)
bad = set()
for tool, args in (("check_identity.py", [pid]), ("check_chair.py", [])):
    p = subprocess.run([sys.executable, f"{HERE}/{tool}"] + args + files, capture_output=True, text=True)
    nfail = 0
    for l in p.stdout.splitlines():
        if l.startswith("FAIL"):
            mm = re.search(r"(r\d{3,}\.xyz)", l)
            if mm: bad.add(mm.group(1)); nfail += 1
            else: sys.exit(f"STOP: unparsable gate output: {l}")
    print(f"  {tool}: {nfail} failed")
good = [f for f in files if os.path.basename(f) not in bad]
for f in good: open(f"{passf}/{os.path.basename(f)}", "w").write(open(f).read())
print(f"{pid}: {len(good)}/{len(files)} passed both gates -> {passf}")
sys.exit(0 if good else 1)
