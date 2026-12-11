#!/usr/bin/env python
"""Identity gate. Usage: python scripts/cosmo_pipeline/check_identity.py PID FILE.xyz [FILE.xyz ...]
Reads ONLY data/master_smiles_frozen.csv (sha256 verified). PASS iff the molecule
perceived from the xyz (bond orders + stereo from 3D) has the master row's canonical
isomeric SMILES, formula and atom count. Does NOT detect 1C4/4C1 ring flips."""
import sys, os, csv, hashlib
from rdkit import Chem
from rdkit.Chem import rdDetermineBonds
from rdkit.Chem.rdMolDescriptors import CalcMolFormula
HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
CSV = os.path.join(ROOT, "data", "master_smiles_frozen.csv")
SHA = os.path.join(ROOT, "data", "master_smiles_frozen.sha256")
if len(sys.argv) < 3: sys.exit(__doc__)
if os.path.exists(SHA):
    want = open(SHA).read().split()[0]; got = hashlib.sha256(open(CSV, "rb").read()).hexdigest()
    if want != got: sys.exit("STOP: frozen table hash mismatch")
pid = sys.argv[1]
rows = {r["pid"]: r for r in csv.DictReader(open(CSV))}
if pid not in rows: sys.exit(f"STOP: {pid} not in master table")
ref = Chem.MolFromSmiles(rows[pid]["smiles"]); refs = Chem.MolToSmiles(ref)
refH = Chem.AddHs(ref); nat = refH.GetNumAtoms(); form = CalcMolFormula(refH)
assert form == rows[pid]["formula"], f"table formula {rows[pid]['formula']} != SMILES formula {form}"
allok = True
for f in sys.argv[2:]:
    ok = True; msgs = []
    m = Chem.MolFromXYZFile(f)
    if m is None: print(f"FAIL {f}: unreadable"); allok = False; continue
    try:
        rdDetermineBonds.DetermineBonds(m, charge=0)
        Chem.AssignStereochemistryFrom3D(m)
        smi = Chem.MolToSmiles(Chem.RemoveHs(m)); fm = CalcMolFormula(m)
    except Exception as e:
        print(f"FAIL {f}: bond perception failed: {e}"); allok = False; continue
    if m.GetNumAtoms() != nat: ok = False; msgs.append(f"atoms {m.GetNumAtoms()} != {nat}")
    if fm != form: ok = False; msgs.append(f"formula {fm} != {form}")
    if len(Chem.GetMolFrags(m)) != 1: ok = False; msgs.append("not a single molecule")
    if smi != refs: ok = False; msgs.append(f"SMILES differs:\n    xyz : {smi}\n    ref : {refs}")
    print(f"{'PASS' if ok else 'FAIL'} {pid} {f} " + " | ".join(msgs)); allok &= ok
print("OVERALL:", "PASS" if allok else "FAIL"); sys.exit(0 if allok else 1)
