import argparse, os, re, json
import numpy as np, pandas as pd
from rdkit import Chem
from rdkit.Chem import Descriptors, rdMolDescriptors
from rdkit.Chem import rdFingerprintGenerator as rfg

ap = argparse.ArgumentParser(description="Export SMILES/name JSONL prompts and RDKit/Morgan features.")
ap.add_argument("--data_dir", default="data")
ap.add_argument("--overwrite", action="store_true")
args = ap.parse_args()

OUTS = [os.path.join(args.data_dir, fn) for fn in ("main_smiles.jsonl", "main_names.jsonl", "main_features.csv")]
if not args.overwrite:
    for o in OUTS: assert not os.path.exists(o), f"{o} exists, refusing to overwrite (use --overwrite)"
LABELS = {"compatible":"compatible","incompatible":"incompatible"}   # change here for yes/no
INSTR = "Predict the COSMO-RS compatibility class (compatible if chi < 0.5) and the chi value."

df = pd.read_csv(os.path.join(args.data_dir, "main_dataset_2100.csv"))
assert len(df) == 2100 and not df[["chi","T_C"]].isna().any().any()
assert set(df.T_C) == {25,50,75,100}

# ---- molecules ----
POLY = df.drop_duplicates("polymer_id").set_index("polymer_id")["polymer_smiles"].to_dict()
SOLV = df.drop_duplicates("solvent_id").set_index("solvent_id")["solvent_smiles"].to_dict()
PNAME = df.drop_duplicates("polymer_id").set_index("polymer_id")["polymer_name"].to_dict()
SNAME = df.drop_duplicates("solvent_id").set_index("solvent_id")["solvent_name"].to_dict()
assert len(POLY)==15 and len(SOLV)==35
mol = {k:Chem.MolFromSmiles(v) for k,v in {**POLY, **SOLV}.items()}
assert all(m is not None for m in mol.values()), "unparseable SMILES"
can = {p:Chem.MolToSmiles(mol[p], isomericSmiles=True) for p in POLY}
assert len(set(can.values())) == 15, "duplicate canonical polymer SMILES"
print("polymer chiral centres:", {p: len(Chem.FindMolChiralCenters(mol[p], includeUnassigned=True, useLegacyImplementation=False)) for p in POLY})

# ---- jsonl (identical template to MVP) ----
def ans(r):
    return f"{LABELS[r.label]}, chi = {r.chi:.3f}"
smi, nam = [], []
for r in df.itertuples():
    meta = {"polymer_id":r.polymer_id,"solvent":r.solvent_id,"T_C":int(r.T_C),
            "fold_solvent":int(r.fold_solvent),"fold_polymer":int(r.fold_polymer)}
    p1 = (f"Polymer (capped dimer, amorphous) SMILES: {POLY[r.polymer_id]}\n"
          f"Solvent: {r.solvent_id} (SMILES: {SOLV[r.solvent_id]})\n"
          f"Temperature: {int(r.T_C)} C\n{INSTR}")
    p2 = (f"Polymer (capped dimer, amorphous): {PNAME[r.polymer_id]}\n"
          f"Solvent: {SNAME[r.solvent_id]}\n"
          f"Temperature: {int(r.T_C)} C\n{INSTR}")
    smi.append({**meta,"prompt":p1,"answer":ans(r)}); nam.append({**meta,"prompt":p2,"answer":ans(r)})

# ---- features ----
gen = rfg.GetMorganGenerator(radius=2, fpSize=1024, includeChirality=True)
fp = {k: gen.GetFingerprintAsNumPy(m).astype(np.uint8) for k,m in mol.items()}
DN = ["MolWt","LogP","TPSA","HBD","HBA","RotB","Rings","FracCSP3","HeavyAtoms"]
def desc(m): return [Descriptors.MolWt(m), Descriptors.MolLogP(m), rdMolDescriptors.CalcTPSA(m),
    rdMolDescriptors.CalcNumHBD(m), rdMolDescriptors.CalcNumHBA(m), rdMolDescriptors.CalcNumRotatableBonds(m),
    rdMolDescriptors.CalcNumRings(m), rdMolDescriptors.CalcFractionCSP3(m), m.GetNumHeavyAtoms()]
for a,b in (("P01","P02"),("P25","P36")):
    nd = int((fp[a]!=fp[b]).sum()); print(f"chiral Morgan differing bits {a}/{b}: {nd}"); assert nd > 0
dsc = {k:desc(m) for k,m in mol.items()}
rows = []
for r in df.itertuples():
    row = {"polymer_id":r.polymer_id,"solvent":r.solvent_id,"T_C":int(r.T_C),"chi":r.chi,
           "label":int(r.label=="incompatible"),"borderline":int(r.borderline),
           "fold_solvent":int(r.fold_solvent),"fold_polymer":int(r.fold_polymer)}
    for n,v in zip(DN, dsc[r.polymer_id]): row["poly_"+n] = v
    for n,v in zip(DN, dsc[r.solvent_id]): row["solv_"+n] = v
    rows.append(row)
feat = pd.DataFrame(rows)
P = pd.DataFrame(np.stack([fp[p] for p in df.polymer_id]), columns=[f"poly_fp{i}" for i in range(1024)])
S = pd.DataFrame(np.stack([fp[s] for s in df.solvent_id]), columns=[f"solv_fp{i}" for i in range(1024)])
feat = pd.concat([feat,P,S], axis=1)
assert feat.shape[0]==2100 and not feat.isna().any().any()

# ---- paranoid validation ----
pat = re.compile(r"^(compatible|incompatible), chi = (-?\d+\.\d{3})$")
n_edge = 0
for name, recs in (("smiles",smi),("names",nam)):
    assert len(recs)==2100 and len({x["prompt"] for x in recs})==2100, f"{name}: prompts not unique"
    for x,r in zip(recs, df.itertuples()):
        m = pat.match(x["answer"]); assert m, x["answer"]
        assert abs(float(m.group(2))-r.chi) <= 5e-4+1e-12
        n_edge += (m.group(1)!=LABELS[("compatible" if float(m.group(2))<0.5 else "incompatible")])
    print(name, "max prompt chars:", max(len(x["prompt"]) for x in recs))
print("rows where rounded chi disagrees with label (cutoff edge):", n_edge)
for fcol,key in (("fold_polymer","polymer_id"),("fold_solvent","solvent")):
    for k in range(1,6):
        te = feat[feat[fcol]==k]; tr = feat[feat[fcol]!=k]
        assert len(te)==420 and len(tr)==1680
        assert not (set(te[key]) & set(tr[key])), f"LEAK {fcol} fold {k}"
        assert 0 < te.label.mean() < 1
print("fold leakage checks: PASS")
for f,recs in ((OUTS[0],smi),(OUTS[1],nam)):
    with open(f,"w") as fh:
        for x in recs: fh.write(json.dumps(x)+"\n")
feat.to_csv(OUTS[2], index=False)
print("WROTE", OUTS, "| features shape", feat.shape)
