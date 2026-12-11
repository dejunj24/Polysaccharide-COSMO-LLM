#!/usr/bin/env python
"""Chair gate (4C1, D-pyranose). Usage: python check_chair.py FILE.xyz [...]
Needs exactly 2 pyranose rings (6 atoms, 1 O, 5 C). Per ring, numbered O5,C1..C5 (C1 = ring C
next to O5 bearing an exocyclic O), the six endocyclic torsions must have signs +,-,+,-,+,-
and 25 <= |t| <= 80 deg. Ring shape only; configuration is checked by check_identity.py."""
import sys
from rdkit import Chem
from rdkit.Chem import rdDetermineBonds, rdMolTransforms as T
SIGN = [1, -1, 1, -1, 1, -1]; LO, HI = 25.0, 80.0
allok = True
for f in sys.argv[1:]:
    name = f.split("/")[-1]
    try:
        m = Chem.MolFromXYZFile(f); rdDetermineBonds.DetermineBonds(m, charge=0)
    except Exception as e:
        print(f"FAIL {name}: bond perception failed: {e}"); allok = False; continue
    conf = m.GetConformer(); msgs = []
    rings = [r for r in m.GetRingInfo().AtomRings() if len(r) == 6
             and [m.GetAtomWithIdx(i).GetSymbol() for i in r].count("O") == 1]
    if len(rings) != 2: msgs.append(f"{len(rings)} pyranose rings found (need 2)")
    for k, r in enumerate(rings, 1):
        o = [i for i in r if m.GetAtomWithIdx(i).GetSymbol() == "O"][0]
        c1 = [n.GetIdx() for n in m.GetAtomWithIdx(o).GetNeighbors() if n.GetIdx() in r
              and any(x.GetSymbol() == "O" and not x.IsInRing() for x in m.GetAtomWithIdx(n.GetIdx()).GetNeighbors())]
        if len(c1) != 1: msgs.append(f"ring {k}: cannot identify C1"); continue
        seq = [o, c1[0]]
        while len(seq) < 6:
            seq.append([n.GetIdx() for n in m.GetAtomWithIdx(seq[-1]).GetNeighbors()
                        if n.GetIdx() in r and n.GetIdx() not in seq][0])
        t = [T.GetDihedralDeg(conf, seq[i], seq[(i+1) % 6], seq[(i+2) % 6], seq[(i+3) % 6]) for i in range(6)]
        if not all(s*x > 0 and LO <= abs(x) <= HI for s, x in zip(SIGN, t)):
            msgs.append(f"ring {k} not 4C1 [" + " ".join(f"{x:.0f}" for x in t) + "]")
    ok = not msgs; allok &= ok
    print(f"{'PASS' if ok else 'FAIL'} {name} " + " | ".join(msgs))
print("OVERALL:", "PASS" if allok else "FAIL"); sys.exit(0 if allok else 1)
