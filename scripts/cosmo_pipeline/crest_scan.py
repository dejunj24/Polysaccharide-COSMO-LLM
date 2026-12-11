"""CREST conformer torsion diagnostic for P01 (cellulose dimer).
Usage (from repo root): python scripts/cosmo_pipeline/crest_scan.py
Reads scratch/crest_P01/{water,toluene}/crest_conformers.xyz (CREST output, not distributed)
and prints phi/psi/omega torsions per conformer."""
import os
from rdkit import Chem
from rdkit.Chem import rdMolTransforms as T, rdDetermineBonds
HART = 627.5095
def tors(f):
    m = Chem.MolFromXYZFile(f); rdDetermineBonds.DetermineBonds(m, charge=0); Chem.SanitizeMol(m)
    conf = m.GetConformer(); A = m.GetAtomWithIdx
    ringO = lambda c: [n for n in A(c).GetNeighbors() if n.GetSymbol()=='O' and n.IsInRing()]
    hits = m.GetSubstructMatches(Chem.MolFromSmarts('[CX4;R]-[OX2;!R]-[CX4;R]'))
    assert len(hits) == 1
    a, o, b = hits[0]
    if not ringO(a): a, b = b, a
    o5 = ringO(a)[0].GetIdx()
    nb = [n.GetIdx() for n in A(b).GetNeighbors() if n.IsInRing() and n.GetSymbol()=='C']
    c5A = [x for x in nb if ringO(x)][0]; c3 = [x for x in nb if x != c5A][0]
    c5B = [n.GetIdx() for n in A(o5).GetNeighbors() if n.GetIdx() != a][0]
    d = lambda *i: T.GetDihedralDeg(conf, *i)
    def om(c5):
        ro = ringO(c5)[0].GetIdx()
        c6 = [n.GetIdx() for n in A(c5).GetNeighbors() if n.GetSymbol()=='C' and not n.IsInRing()][0]
        o6 = [n.GetIdx() for n in A(c6).GetNeighbors() if n.GetSymbol()=='O'][0]
        return d(ro, c5, c6, o6)
    return d(o5, a, o, b), d(a, o, b, c3), om(c5A), om(c5B)
for solv in ("water", "toluene"):
    L = open(f"scratch/crest_P01/{solv}/crest_conformers.xyz").read().splitlines()
    n = int(L[0]); blk = n + 2
    out = f"scratch/crest_P01/{solv}/split"; os.makedirs(out, exist_ok=True)
    rows = []
    for i in range(len(L) // blk):
        ch = L[i*blk:(i+1)*blk]; f = f"{out}/c{i+1:02d}.xyz"
        if not os.path.exists(f): open(f, "w").write("\n".join(ch) + "\n")
        e = float(ch[1].split()[0])
        try: rows.append((e, f, *tors(f)))
        except Exception as ex: rows.append((e, f, None, None, None, None))
    e0 = rows[0][0]
    print(f"\n=== CREST {solv}: {len(rows)} conformers (GFN-FF energies, kcal/mol rel to first)")
    print("  phi>0:", sum(1 for r in rows if r[2] is not None and r[2] > 0))
    for e, f, p, s, wa, wb in rows:
        t = "tors failed" if p is None else f"phi {p:5.0f} psi {s:5.0f} omA {wa:5.0f} omB {wb:5.0f}"
        print(f"  {os.path.basename(f)} rel {(e-e0)*HART:5.2f}  {t}")
