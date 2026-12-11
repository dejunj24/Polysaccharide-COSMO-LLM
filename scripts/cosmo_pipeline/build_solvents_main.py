"""Build the 25 additional solvent geometries for the main study (non-overwriting).
Recipe: RDKit ETKDG (seed 7) -> MMFF -> top-N -> xtb --gfn2 --opt tight -> lowest energy.
FLOPPY solvents use more embeds / xtb candidates."""
import os, re, csv, subprocess, shutil
from rdkit import Chem
from rdkit.Chem import AllChem

SOLV = {
 "ethanol": "CCO", "propanol1": "CCCO", "propanol2": "CC(C)O", "butanol1": "CCCCO",
 "ethyleneglycol": "OCCO", "formicacid": "OC=O", "aceticacid": "CC(=O)O", "formamide": "NC=O",
 "dmf": "CN(C)C=O", "nmp": "CN1CCCC1=O", "acetonitrile": "CC#N",
 "nitromethane": "C[N+](=O)[O-]", "pyridine": "c1ccncc1", "mek": "CCC(C)=O",
 "dioxane": "C1COCCO1", "diethylether": "CCOCC", "methylacetate": "COC(C)=O",
 "dcm": "ClCCl", "dce": "ClCCCl", "ccl4": "ClC(Cl)(Cl)Cl", "chlorobenzene": "Clc1ccccc1",
 "benzene": "c1ccccc1", "anisole": "COc1ccccc1", "cyclohexane": "C1CCCCC1", "heptane": "CCCCCCC",
}
FLOPPY = {"propanol1", "propanol2", "butanol1", "ethyleneglycol", "formicacid", "aceticacid",
          "diethylether", "heptane", "ethanol", "methylacetate", "mek", "anisole", "dce"}
assert len(SOLV) == 25
os.makedirs("solvents/work", exist_ok=True)
rows = []
for name, smi in SOLV.items():
    out_xyz = f"solvents/{name}.xyz"
    if os.path.exists(out_xyz):
        print(f"{name:15s} SKIP (exists)"); continue
    mh = Chem.AddHs(Chem.MolFromSmiles(smi))
    nemb, ntop = (60, 8) if name in FLOPPY else (20, 5)
    cids = list(AllChem.EmbedMultipleConfs(mh, nemb, randomSeed=7))
    res = AllChem.MMFFOptimizeMoleculeConfs(mh, maxIters=2000)
    order = sorted(range(len(cids)), key=lambda i: res[i][1])[:ntop]
    charge = Chem.GetFormalCharge(mh)
    best, energies = (None, None), []
    for k, i in enumerate(order):
        d = f"solvents/work/{name}_{k}"
        os.makedirs(d, exist_ok=True)
        Chem.MolToXYZFile(mh, f"{d}/in.xyz", confId=cids[i])
        o = subprocess.run(["xtb", "in.xyz", "--gfn2", "--opt", "tight", "--chrg", str(charge),
                            "--parallel", "1"], cwd=d, capture_output=True, text=True).stdout
        m = re.findall(r"TOTAL ENERGY\s+(-?\d+\.\d+)", o)
        if not m or not os.path.exists(f"{d}/xtbopt.xyz"):
            continue
        e = float(m[-1]); energies.append(e)
        if best[0] is None or e < best[0]:
            best = (e, f"{d}/xtbopt.xyz")
    if best[1] is None:
        print(f"{name:15s} FAILED"); continue
    shutil.copy(best[1], out_xyz)
    spread = (max(energies) - min(energies)) * 627.509
    print(f"{name:15s} atoms={mh.GetNumAtoms():3d} E={best[0]:.6f} Eh  ncand={len(energies)} spread={spread:.2f} kcal/mol")
    rows.append([name, smi, mh.GetNumAtoms(), charge, f"{best[0]:.6f}", len(energies), f"{spread:.2f}"])
if rows:
    os.makedirs("data", exist_ok=True)
    p = "data/build_solvents_main.csv"
    new = not os.path.exists(p)
    with open(p, "a", newline="") as f:
        w = csv.writer(f)
        if new:
            w.writerow(["name", "smiles", "atoms", "charge", "E_gfn2_Eh", "ncand", "spread_kcal"])
        w.writerows(rows)
