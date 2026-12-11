import argparse, glob, os, hashlib
import numpy as np, pandas as pd

ap = argparse.ArgumentParser(description="Assemble the 2,100-row COSMO-RS dataset.")
ap.add_argument("--data_dir", default="data")
ap.add_argument("--chi_dir", default="data/chi_prod")
ap.add_argument("--out", default=None)
ap.add_argument("--overwrite", action="store_true")
args = ap.parse_args()

OUT = args.out or os.path.join(args.data_dir, "main_dataset_2100.csv")
if not args.overwrite:
    assert not os.path.exists(OUT), f"{OUT} exists, refusing to overwrite (use --overwrite)"
os.makedirs(os.path.dirname(OUT) or ".", exist_ok=True)

# ---- master SMILES (sha-verified) ----
master_csv = os.path.join(args.data_dir, "master_smiles_frozen.csv")
master_sha = os.path.join(args.data_dir, "master_smiles_frozen.sha256")
if os.path.exists(master_sha):
    exp = open(master_sha).read().split()[0]
    got = hashlib.sha256(open(master_csv, "rb").read()).hexdigest()
    assert exp == got, "master SMILES sha256 mismatch"
M = pd.read_csv(master_csv).set_index("pid")
assert len(M) == 15

POLY_CLASS = {"P01":"native","P02":"native","P03":"native","P04":"native","P06":"native",
 "P08":"native","P09":"native","P13":"ether","P17":"ether","P25":"ester","P26":"ester",
 "P36":"ester","P30":"hydroxyalkyl_acid","P33":"hydroxyalkyl_acid","P39":"aromatic"}
N_CONFS = {p:10 for p in POLY_CLASS}; N_CONFS.update({"P03":15,"P33":15,"P04":20,"P09":20})
FOLD_POLY = {1:["P01","P25","P13"],2:["P02","P36","P17"],3:["P03","P26","P30"],
             4:["P04","P06","P33"],5:["P08","P09","P39"]}
fold_polymer = {p:k for k,v in FOLD_POLY.items() for p in v}
assert sorted(fold_polymer) == sorted(M.index) == sorted(POLY_CLASS)

# ---- solvents: name -> (smiles, class, common name) ----
S = {
 "water":("O","protic","water"), "methanol":("CO","protic","methanol"),
 "ethanol":("CCO","protic","ethanol"), "propanol1":("CCCO","protic","1-propanol"),
 "propanol2":("CC(C)O","protic","2-propanol"), "butanol1":("CCCCO","protic","1-butanol"),
 "ethyleneglycol":("OCCO","protic","ethylene glycol"), "formicacid":("OC=O","protic","formic acid"),
 "aceticacid":("CC(=O)O","protic","acetic acid"), "formamide":("NC=O","protic","formamide"),
 "dmso":("CS(C)=O","polar_aprotic","dimethyl sulfoxide"), "dmac":("CC(=O)N(C)C","polar_aprotic","N,N-dimethylacetamide"),
 "dmf":("CN(C)C=O","polar_aprotic","N,N-dimethylformamide"), "nmp":("CN1CCCC1=O","polar_aprotic","N-methyl-2-pyrrolidone"),
 "acetone":("CC(C)=O","polar_aprotic","acetone"), "mek":("CCC(C)=O","polar_aprotic","methyl ethyl ketone"),
 "acetonitrile":("CC#N","polar_aprotic","acetonitrile"), "nitromethane":("C[N+](=O)[O-]","polar_aprotic","nitromethane"),
 "pyridine":("c1ccncc1","polar_aprotic","pyridine"),
 "thf":("C1CCOC1","ether_ester","tetrahydrofuran"), "dioxane":("C1COCCO1","ether_ester","1,4-dioxane"),
 "diethylether":("CCOCC","ether_ester","diethyl ether"), "ethylacetate":("CCOC(C)=O","ether_ester","ethyl acetate"),
 "methylacetate":("COC(C)=O","ether_ester","methyl acetate"),
 "chloroform":("ClC(Cl)Cl","halogenated","chloroform"), "dcm":("ClCCl","halogenated","dichloromethane"),
 "dce":("ClCCCl","halogenated","1,2-dichloroethane"), "ccl4":("ClC(Cl)(Cl)Cl","halogenated","carbon tetrachloride"),
 "chlorobenzene":("Clc1ccccc1","halogenated","chlorobenzene"),
 "toluene":("Cc1ccccc1","aromatic","toluene"), "benzene":("c1ccccc1","aromatic","benzene"),
 "anisole":("COc1ccccc1","aromatic","anisole"),
 "hexane":("CCCCCC","apolar","hexane"), "heptane":("CCCCCCC","apolar","heptane"),
 "cyclohexane":("C1CCCCC1","apolar","cyclohexane"),
}
assert len(S) == 35
nb = pd.read_csv(os.path.join(args.data_dir, "build_solvents_main.csv")).set_index("name")["smiles"]
for n,smi in nb.items(): assert S[n][0] == smi, f"SMILES mismatch {n}"
PILOT = {"water":"O","methanol":"CO","dmso":"CS(C)=O","dmac":"CC(=O)N(C)C","acetone":"CC(C)=O",
 "thf":"C1CCOC1","ethylacetate":"CCOC(C)=O","chloroform":"ClC(Cl)Cl","toluene":"Cc1ccccc1","hexane":"CCCCCC"}
for n,smi in PILOT.items(): assert S[n][0] == smi, f"pilot SMILES mismatch {n}"

# ---- load prod CSVs ----
fr = []
for f in sorted(glob.glob(os.path.join(args.chi_dir, "chi_P*_prod.csv"))):
    d = pd.read_csv(f); d["polymer_id"] = os.path.basename(f).split("_")[1]; fr.append(d)
a = pd.concat(fr, ignore_index=True)
assert len(a) == 2100 and not a.isna().any().any()
assert set(a.polymer_id) == set(M.index) and set(a.solvent) == set(S)
assert not a.duplicated(["polymer_id","solvent","T_K"]).any()
assert (a.groupby("polymer_id").size() == 140).all() and (a.groupby("solvent").size() == 60).all()
assert set(np.round(a.T_K,2)) == {298.15,323.15,348.15,373.15}

a["chi"] = a["chi_res_masked"]
a["label"] = np.where(a.chi < 0.5, "compatible", "incompatible")
a["borderline"] = (a.chi - 0.5).abs() < 0.10
assert (a.label=="incompatible").sum() == 685, (a.label=="incompatible").sum()
assert a.borderline.sum() == 160, a.borderline.sum()

# ---- solvent folds (supervisor 1.2) ----
inc = (a.label=="incompatible"); rate = inc.groupby(a.solvent).mean()
EXPECT = {"acetone","dcm","dioxane","dmac","dmf","dmso","mek","methylacetate","nmp","pyridine"}
always = sorted(rate[rate==0].index)
assert set(always) == EXPECT, f"always-compatible set changed: {set(always) ^ EXPECT}"
fs = {s:i%5+1 for i,s in enumerate(always)}
fs.update({"water":1,"heptane":2,"hexane":3,"cyclohexane":4})
rest = sorted([s for s in S if s not in fs], key=lambda s:(-rate[s], s))
fs[rest[0]] = 5; anchor5 = rest[0]; rest = rest[1:]
assert len(rest) == 20
snake = [1,2,3,4,5,5,4,3,2,1]*2
for s,k in zip(rest, snake): fs[s] = k
assert len(fs) == 35 and all(sum(v==k for v in fs.values()) == 7 for k in range(1,6))

# ---- assemble ----
a["polymer_name"] = a.polymer_id.map(M["name"]); a["polymer_smiles"] = a.polymer_id.map(M["smiles"])
a["polymer_class"] = a.polymer_id.map(POLY_CLASS); a["n_confs"] = a.polymer_id.map(N_CONFS)
a["low_confidence"] = a.polymer_id.eq("P09")
a["solvent_id"] = a.solvent; a["solvent_smiles"] = a.solvent.map(lambda s:S[s][0])
a["solvent_class"] = a.solvent.map(lambda s:S[s][1]); a["solvent_name"] = a.solvent.map(lambda s:S[s][2])
a["T_C"] = np.round(a.T_K-273.15).astype(int)
a["fold_solvent"] = a.solvent.map(fs); a["fold_polymer"] = a.polymer_id.map(fold_polymer)
cols = ["polymer_id","polymer_name","polymer_class","polymer_smiles","solvent_id","solvent_name",
 "solvent_class","solvent_smiles","T_K","T_C","chi","label","lng_tot_masked","lng_comb",
 "chi_res_unmasked","borderline","n_confs","low_confidence","fold_solvent","fold_polymer"]
a = a.sort_values(["polymer_id","solvent_id","T_K"]).reset_index(drop=True)[cols]

# ---- leakage + balance checks ----
for fcol in ("fold_solvent","fold_polymer"):
    assert (a.groupby(fcol).size() == 420).all()
    fr_ = (a.label=="incompatible").groupby(a[fcol]).mean()
    assert ((fr_>0)&(fr_<1)).all(), f"single-class fold in {fcol}"
    print(f"\n{fcol}: incompatible fraction per fold\n", fr_.round(3).to_string())
assert a.groupby("solvent_id").fold_solvent.nunique().max() == 1
assert a.groupby("polymer_id").fold_polymer.nunique().max() == 1
print("\nfold_solvent members:")
for k in range(1,6): print(k, sorted(s for s,v in fs.items() if v==k))
print("fold-5 solvent anchor (highest remaining rate):", anchor5)

# ---- summaries ----
print("\nOverall incompatible: %d/2100 (%.1f%%), borderline %d" % ((a.label=="incompatible").sum(),
      100*(a.label=="incompatible").mean(), a.borderline.sum()))
print("Cutoff sensitivity (% incompatible):", {c: round(100*(a.chi>=c).mean(),1) for c in (0.4,0.5,0.6)})
print("chi vs lng_tot_masked: Pearson %.3f, Spearman %.3f" % (a.chi.corr(a.lng_tot_masked),
      a.chi.corr(a.lng_tot_masked, method="spearman")))
print("\nPer-polymer incompatible /140:\n", (a.label=="incompatible").groupby(a.polymer_id).sum().to_string())
print("\nPer-solvent incompatible /60 (fold):")
t = (a.label=="incompatible").groupby(a.solvent_id).sum()
for s in sorted(S, key=lambda s:(fs[s], s)): print(f"  F{fs[s]} {s:15s} {t[s]:3d}")
a.to_csv(OUT, index=False)
print("\nWROTE", OUT, a.shape)
