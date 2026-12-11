import sys, os, csv, glob, json, hashlib
from rdkit import Chem
HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
TAB = os.path.join(ROOT, 'data', 'master_smiles_frozen.csv')
SHA = os.path.join(ROOT, 'data', 'master_smiles_frozen.sha256')
got = hashlib.sha256(open(TAB, 'rb').read()).hexdigest()
if os.path.exists(SHA):
    want = open(SHA).read().split()[0]
    assert want == got, 'master table hash mismatch'
LINK = {'P03': 6, 'P04': 3}
RAD = {'H': 0.31, 'C': 0.76, 'N': 0.71, 'O': 0.66}

def analyze(pid, smi):
    m = Chem.AddHs(Chem.MolFromSmiles(smi))
    sym = lambda i: m.GetAtomWithIdx(i).GetSymbol()
    nb = lambda i: [a.GetIdx() for a in m.GetAtomWithIdx(i).GetNeighbors()]
    rings = [r for r in m.GetRingInfo().AtomRings() if len(r) == 6
             and sum(sym(i) == 'O' for i in r) == 1
             and all(sym(i) in ('C', 'O') for i in r)]
    assert len(rings) == 2, f'{pid}: {len(rings)} pyranose rings'
    def number(r):
        o5 = [i for i in r if sym(i) == 'O'][0]
        c1s = [c for c in nb(o5) if c in r and any(sym(x) == 'O' and x not in r for x in nb(c))]
        assert len(c1s) == 1, f'{pid}: anomeric C ambiguous'
        order = [c1s[0]]; prev = o5; cur = c1s[0]
        for _ in range(4):
            nxt = [x for x in nb(cur) if x in r and x != prev and x != o5]
            assert len(nxt) == 1
            prev, cur = cur, nxt[0]; order.append(cur)
        return order
    def exoO(c, r): return [x for x in nb(c) if sym(x) == 'O' and x not in r]
    def methyl(o): return [x for x in nb(o) if sym(x) == 'C' and len(nb(x)) == 4
                           and sum(sym(y) == 'H' for y in nb(x)) == 3]
    A = B = None
    for r in rings:
        order = number(r)
        oexo = exoO(order[0], r)[0]
        if methyl(oexo): A = (r, order, oexo)
        else: B = (r, order, oexo)
    assert A and B, f'{pid}: could not assign ring A/B'
    pos = LINK.get(pid, 4); rB, ordB, _ = B
    if pos == 6:
        c6 = [x for x in nb(ordB[4]) if sym(x) == 'C' and x not in rB]
        assert len(c6) == 1
        oB = [x for x in nb(c6[0]) if sym(x) == 'O']
    else:
        oB = exoO(ordB[pos - 1], rB)
    assert len(oB) == 1, f'{pid}: cap-B oxygen ambiguous'
    mA, mB = methyl(A[2]), methyl(oB[0])
    assert len(mA) == 1 and len(mB) == 1, f'{pid}: cap methyl not found'
    caps = {}
    for tag, c, o in (('A', mA[0], A[2]), ('B', mB[0], oB[0])):
        hs = [y for y in nb(c) if sym(y) == 'H']
        assert len(hs) == 3
        caps[tag] = {'C': c, 'H': sorted(hs), 'O_kept_active': o}
    cap_atoms = sorted([caps[t]['C'] for t in caps] + [h for t in caps for h in caps[t]['H']])
    assert len(cap_atoms) == 8 and len(set(cap_atoms)) == 8
    bonds = {frozenset((b.GetBeginAtomIdx(), b.GetEndAtomIdx())) for b in m.GetBonds()}
    return m, caps, cap_atoms, bonds, pos

def xyz_bonds(f, n, els):
    L = open(f).read().split('\n'); assert int(L[0]) == n
    P = [(l.split()[0], tuple(map(float, l.split()[1:4]))) for l in L[2:2 + n]]
    assert [p[0] for p in P] == els
    out = set()
    for i in range(n):
        for j in range(i + 1, n):
            d = sum((a - b) ** 2 for a, b in zip(P[i][1], P[j][1])) ** 0.5
            if d < RAD[P[i][0]] + RAD[P[j][0]] + 0.45: out.add(frozenset((i, j)))
    return out

pid = sys.argv[1]
row = {r['pid']: r for r in csv.DictReader(open(TAB))}[pid]
m, caps, cap_atoms, bonds, pos = analyze(pid, row['smiles'])
els = [a.GetSymbol() for a in m.GetAtoms()]
print(f"{pid}: atoms={m.GetNumAtoms()} link={pos} capA C{caps['A']['C']}(H {caps['A']['H']}) "
      f"capB C{caps['B']['C']}(H {caps['B']['H']}) cap_atoms={cap_atoms}")
files = sorted(glob.glob(f'polymers/{pid}/dft/{pid}_*.xyz'))
if not files:
    print(f'{pid}: SMILES-level only (no staged xyz), caps.json not written'); sys.exit(0)
for f in files:
    xb = xyz_bonds(f, m.GetNumAtoms(), els)
    if xb != bonds:
        print(f'{pid}: BOND GRAPH MISMATCH in {f}: extra={len(xb-bonds)} missing={len(bonds-xb)}'); sys.exit(1)
out = f'polymers/{pid}/caps.json'
if os.path.exists(out): print(f'{out} exists, not overwriting'); sys.exit(0)
json.dump({'pid': pid, 'master_sha256': got, 'n_atoms': m.GetNumAtoms(), 'link_position': pos,
           'cap_A': caps['A'], 'cap_B': caps['B'], 'cap_atoms': cap_atoms,
           'conformers_checked': [os.path.basename(f) for f in files]}, open(out, 'w'), indent=1)
print(f'{pid}: caps.json written, {len(files)} conformers bond-graph verified')
