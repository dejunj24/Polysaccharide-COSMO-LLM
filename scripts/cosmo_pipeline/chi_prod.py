import os, sys, csv
import numpy as np
import opencosmorspy.molecules as M
from opencosmorspy.cosmors import COSMORS
from opencosmorspy.parameterization import openCOSMORS24a

MAIN = os.environ.get("COSMO_WORK_DIR", ".")
SENS = f"{MAIN}/sens_orca_{sys.argv[1]}"
SOLVDIR = f"{MAIN}/orca_runs"
if len(sys.argv) not in (2, 3): print("usage: python scripts/cosmo_pipeline/chi_prod.py PID [NAT]"); sys.exit(1)
PID = sys.argv[1]
NAT = int(sys.argv[2]) if len(sys.argv) == 3 else None
OUT = os.environ.get("CHI_OUT", f"data/chi_prod/chi_{PID}_prod.csv"); os.makedirs(os.path.dirname(OUT), exist_ok=True)
assert os.environ.get("CONF"), "set CONF=... (production conformer list differs per polymer)"
CONF = os.environ["CONF"].split(",")
SOLV = ["water","methanol","dmso","dmac","acetone","thf","ethylacetate","chloroform","toluene","hexane"] + ['ethanol', 'propanol1', 'propanol2', 'butanol1', 'ethyleneglycol', 'formicacid', 'aceticacid', 'formamide', 'dmf', 'nmp', 'acetonitrile', 'nitromethane', 'pyridine', 'mek', 'dioxane', 'diethylether', 'methylacetate', 'dcm', 'dce', 'ccl4', 'chlorobenzene', 'benzene', 'anisole', 'cyclohexane', 'heptane']
TEMPS = [298.15, 323.15, 348.15, 373.15]
XS = 1e-6
KB, H2KJ = 0.0083144626, 2625.4996394799
RAD = {"H": 0.31, "C": 0.76, "O": 0.66, "N": 0.71}
bad = []

def die(msg):
    print("STOP:", msg); sys.exit(1)
if os.path.exists(OUT): die(f"{OUT} exists; move it first (no overwrite)")

def cpath(name):
    p = os.path.abspath(f"{SOLVDIR if name.startswith('solv_') else SENS}/{name}/{name}.solute.orcacosmo")
    if not os.path.isfile(p): die("missing " + p)
    return p
def spath(s): return cpath("solv_" + s)

def read_atoms(p):
    L = open(p).read().splitlines()
    i = next(k for k, l in enumerate(L) if l.strip() == "#XYZ_FILE"); n = int(L[i+1])
    return [(t[0], float(t[1]), float(t[2]), float(t[3])) for t in (l.split() for l in L[i+3:i+3+n])]

def read_energy(p):
    for l in open(p):
        if l.startswith("FINAL SINGLE POINT ENERGY"): return float(l.split()[-1])
    die("no energy in " + p)

def cap_atoms(at):
    n = len(at); N = [[] for _ in at]
    for a in range(n):
        for b in range(a+1, n):
            d = sum((x-y)**2 for x, y in zip(at[a][1:], at[b][1:])) ** 0.5
            if d < RAD[at[a][0]] + RAD[at[b][0]] + 0.4: N[a].append(b); N[b].append(a)
    ids, cs = set(), []
    for i, a in enumerate(at):
        if a[0] != "C": continue
        h = [x for x in N[i] if at[x][0] == "H"]; hv = [x for x in N[i] if at[x][0] != "H"]
        if len(h) == 3 and len(hv) == 1 and at[hv[0]][0] == "O": ids |= {i, *h}; cs.append(i)
    return ids, sorted(cs)

def cap_atoms2(at):
    n = len(at); N = [[] for _ in at]
    for a in range(n):
        for b in range(a+1, n):
            d = sum((x-y)**2 for x, y in zip(at[a][1:], at[b][1:])) ** 0.5
            if d < RAD[at[a][0]] + RAD[at[b][0]] + 0.4: N[a].append(b); N[b].append(a)
    heavy = [i for i, a in enumerate(at) if a[0] != "H"]
    hn = {i: [j for j in N[i] if at[j][0] != "H"] for i in heavy}
    rings = set()
    def dfs(path):
        if len(path) == 6:
            if path[0] in hn[path[-1]]:
                sym = [at[k][0] for k in path]
                if sym.count("O") == 1 and sym.count("C") == 5: rings.add(frozenset(path))
            return
        for j in hn[path[-1]]:
            if j > path[0] and j not in path: dfs(path + [j])
    for i in heavy: dfs([i])
    if len(rings) != 2: die(f"expected 2 pyranose rings, found {len(rings)}")
    rc = {k for r in rings for k in r if at[k][0] == "C"}
    ids, cs = set(), []
    for i, a in enumerate(at):
        if a[0] != "C": continue
        h = [x for x in N[i] if at[x][0] == "H"]; hv = [x for x in N[i] if at[x][0] != "H"]
        if len(h) == 3 and len(hv) == 1 and at[hv[0]][0] == "O" and any(k in rc for k in hn[hv[0]]):
            ids |= {i, *h}; cs.append(i)
    return ids, sorted(cs)

# ---- mask patch: delete cap segments AFTER sigma averaging (A2') ----
MASK, STATS = {}, {}
SEGARR = ["seg_nr","seg_atm_nr","seg_pos","seg_charge","seg_area","seg_sigma_raw",
          "seg_potential","seg_sigma","seg_sigma_orth","seg_elmnt_nr","seg_group"]
_orig = M.COSMOStruct.convert_properties
def _patched(self, r_av, mf_r_av_corr):
    _orig(self, r_av, mf_r_av_corr)
    key = os.path.abspath(self.filepath)
    if key not in MASK: return
    n = len(self.seg_area); a0 = float(np.sum(self.seg_area))
    keep = ~np.isin(self.seg_atm_nr, sorted(MASK[key]))
    for nm in SEGARR:
        arr = getattr(self, nm, None)
        if arr is not None and hasattr(arr, "__len__") and len(arr) == n:
            setattr(self, nm, np.asarray(arr)[keep])
    STATS[key] = (n, int(keep.sum()), a0, float(np.sum(self.seg_area)))
M.COSMOStruct.convert_properties = _patched

def make_crs():
    try: par = openCOSMORS24a()
    except TypeError: par = openCOSMORS24a
    return COSMORS(par)

import json
CAPS = json.load(open(f"{MAIN}/polymers/{sys.argv[1]}/caps.json"))
def cap_from_json(at):
    if len(at) != CAPS["n_atoms"]: die(f"caps.json n_atoms {CAPS['n_atoms']} != {len(at)}")
    n = len(at); N = [[] for _ in at]
    for x in range(n):
        for y in range(x+1, n):
            d = sum((u-v)**2 for u, v in zip(at[x][1:], at[y][1:])) ** 0.5
            if d < RAD[at[x][0]] + RAD[at[y][0]] + 0.4: N[x].append(y); N[y].append(x)
    ids = set(CAPS["cap_atoms"]); cs = sorted([CAPS["cap_A"]["C"], CAPS["cap_B"]["C"]])
    for ck, cap in (("cap_A", CAPS["cap_A"]), ("cap_B", CAPS["cap_B"])):
        c = cap["C"]; hh = sorted(i for i in N[c] if at[i][0] == "H"); hv = [i for i in N[c] if at[i][0] != "H"]
        if at[c][0] != "C" or hh != sorted(cap["H"]) or hv != [cap["O_kept_active"]] or at[hv[0]][0] != "O":
            die(f"caps.json {ck} inconsistent with geometry: C{c} H{hh} heavy{hv}")
    if ids != {*cs, *CAPS["cap_A"]["H"], *CAPS["cap_B"]["H"]}: die("caps.json cap_atoms inconsistent")
    return ids, cs

# ---- stage 0: caps + conformer energies ----
E = np.array([read_energy(cpath(c)) for c in CONF]) * H2KJ
cap, cs_ref, ids_ref = {}, None, None
for c in CONF:
    at = read_atoms(cpath(c))
    NAT = len(at) if NAT is None else NAT
    if len(at) != NAT: die(f"{c}: {len(at)} atoms, expected {NAT}")
    ids2, cs2 = cap_atoms2(at)
    ids, cs = cap_from_json(at)
    if len(cs2) == 2 and (cs2 != cs or ids2 != ids): die(f"{c}: ring finder {cs2} disagrees with caps.json {cs}")
    if len(cs2) != 2: print(f"  NOTE {c}: ring finder gave {len(cs2)} methyl C; using caps.json {cs}")
    if len(cs) != 2 or len(ids) != 8: die(f"{c}: need exactly 2 methyl caps / 8 atoms, got {cs} {sorted(ids)}")
    if cs_ref is None: cs_ref, ids_ref = cs, ids
    elif cs != cs_ref or ids != ids_ref: die(f"{c}: caps {cs} differ from {CONF[0]} {cs_ref}")
    cap[c] = ids
def weights(T):
    w = np.exp(-(E - E.min()) / (KB * T)); return w / w.sum()
print("STAGE 0 OK. methyl C idx:", cs_ref, " cap atoms:", sorted(ids_ref))
print("  energies read from .solute.orcacosmo (first FINAL SINGLE POINT ENERGY line):")
for c, e in zip(CONF, (E - E.min()) / 4.184): print(f"    {c}: rel {e:6.2f} kcal/mol")
for T in TEMPS: print(f"  weights {CONF} at {T} K:", np.round(weights(T), 4))

# ---- stage A: pipeline validation, solvents at infinite dilution in WATER (total ln gamma) ----
print("\nSTAGE A: ln gamma_inf (total) of solvent in water, 298.15 K")
gA = {}
for s in SOLV:
    if s == "water": continue
    crs = make_crs(); crs.add_molecule([spath(s)]); crs.add_molecule([spath("water")])
    crs.add_job(np.array([1e-6, 1 - 1e-6]), 298.15, "pure_component")
    r = crs.calculate(); gA[s] = float(r["tot"]["lng"][0, 0])
approx = {"methanol":0.5,"acetone":1.9,"ethylacetate":4.1,"chloroform":6.7,"toluene":9.2,"hexane":13}
for s, v in gA.items(): print(f"  {s:13s} {v:8.2f}   (rough expt-from-solubility: {approx.get(s,'-')})")
chain = ["methanol","acetone","ethylacetate","chloroform","toluene","hexane"]
okA = all(gA[a] < gA[b] for a, b in zip(chain, chain[1:])) and gA["hexane"] > 8 and all(np.isfinite(list(gA.values())))
print("  STAGE A:", "PASS" if okA else "FAIL")
if not okA: die("pipeline validation failed; do not trust chi. Paste this output.")

# ---- stage B: P01 chi ----
def one(sol, masked):
    MASK.clear(); STATS.clear()
    if masked:
        for c in CONF: MASK[cpath(c)] = set(cap[c])
    crs = make_crs(); crs.add_molecule([spath(sol)])
    for c in CONF: crs.add_molecule([cpath(c)])
    if masked:
        fr = []
        for c in CONF:
            st = STATS.get(cpath(c))
            if st is None: die("mask NOT applied (convert_properties not reached)")
            f = 1 - st[3] / st[2]
            if sol == SOLV[0]: print(f"  mask {c}: segments {st[0]} -> {st[1]}, area removed {100*f:.2f}%")
            fr.append(f)
            if not (0.10 < f < 0.30) or max(fr) - min(fr) > 0.010: bad.append(f"{c}: removed area fraction {f:.3f} (spread {max(fr)-min(fr):.3f})")
    labels = []
    def add(lab, T, xs):
        crs.add_job(np.concatenate([[xs], (1 - xs) * weights(T)]), T, "pure_component"); labels.append((lab, T))
    for T in TEMPS: add("main", T, XS)
    add("xs1e-5", 298.15, 1e-5); add("xs1e-7", 298.15, 1e-7); add("pure", 298.15, 1 - 1e-6)
    r = crs.calculate(); out = {}
    for i, k in enumerate(labels):
        out[k] = {q: float(r[q]["lng"][i, 0]) for q in ("enth", "comb", "tot")}
        if not all(np.isfinite(list(out[k].values()))): die(f"NaN/inf for {sol} {k} masked={masked}")
    tag = f"{sol}/{'masked' if masked else 'unmasked'}"
    m = out[("main", 298.15)]["enth"]
    if abs(out[("pure", 298.15)]["enth"]) > 1e-3 or abs(out[("pure", 298.15)]["tot"]) > 1e-3: bad.append(tag + ": pure limit lng != 0")
    for lab in ("xs1e-5", "xs1e-7"):
        if abs(out[(lab, 298.15)]["enth"] - m) > 2e-3: bad.append(f"{tag}: chi depends on x_solvent ({lab})")
    return out

def single(sol, c, T):
    MASK.clear(); MASK[cpath(c)] = set(cap[c])
    crs = make_crs(); crs.add_molecule([spath(sol)]); crs.add_molecule([cpath(c)])
    crs.add_job(np.array([XS, 1 - XS]), T, "pure_component")
    return float(crs.calculate()["enth"]["lng"][0, 0])

print("\nSTAGE B: chi = ln gamma_res_inf of solvent in P01 pseudo-phase (pure-solvent reference)")
res_m, rows = {}, []
print(f"  {'solvent':13s} {'T/K':>7s} {'chi_masked':>11s} {'chi_unmask':>11s} {'lng_tot_m':>10s} {'lng_comb':>9s}")
for s in SOLV:
    om, ou = one(s, True), one(s, False); res_m[s] = {}
    for T in TEMPS:
        cm, cu = om[("main", T)], ou[("main", T)]; res_m[s][T] = cm["enth"]
        print(f"  {s:13s} {T:7.2f} {cm['enth']:11.3f} {cu['enth']:11.3f} {cm['tot']:10.3f} {cm['comb']:9.3f}")
        rows.append([s, T, cm["enth"], cu["enth"], cm["tot"], cm["comb"]])
with open(OUT, "w", newline="") as f:
    w = csv.writer(f); w.writerow(["solvent","T_K","chi_res_masked","chi_res_unmasked","lng_tot_masked","lng_comb"]); w.writerows(rows)

print(f"\nDMSO/HEXANE REFERENCE for {PID} (P01 = Day-1 gate; informational for other polymers):")
for T in TEMPS:
    d, h = res_m["dmso"][T], res_m["hexane"][T]
    print(f"  T={T}: DMSO chi={d:.3f} -> {'PASS' if d < 0.5 else 'FAIL'} (<0.5);  hexane chi={h:.3f} -> {'PASS' if h >= 0.5 else 'FAIL'} (>=0.5)")
print("\nSANITY FAILURES:", bad if bad else "none")
sys.exit(2 if bad else 0)
