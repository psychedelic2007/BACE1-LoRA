#!/usr/bin/env python3
"""Recompute every manuscript MD number over the ten-ligand / 30-replicate set."""

import os as _os
BACE1_ROOT = _os.environ.get("BACE1_ROOT")
if not BACE1_ROOT:
    raise SystemExit(
        "Set BACE1_ROOT to the directory holding the pipeline's outputs.\n"
        "  export BACE1_ROOT=/path/to/your/bace1-workdir\n"
        "See the README, section 'Where the data lives'.")

import json, itertools, statistics as st
from pathlib import Path
import numpy as np

MD = Path(_os.path.join(BACE1_ROOT, "bace1_md"))
SYS = MD / "systems"
ADAPT = ["lora_0040", "lora_0117", "lora_0342"]
UNAD  = ["pre_0080", "pre_0385", "pre_0452"]
CLIN  = ["atabecestat", "lanabecestat", "verubecestat", "elenbecestat"]
ALL = ADAPT + UNAD + CLIN
ARM = {**{s: "adapted" for s in ADAPT}, **{s: "unadapted" for s in UNAD},
       **{s: "reference" for s in CLIN}}
EQ = 10.0

def rd(p, s=1.0):
    m = np.array([l.split() for l in p.read_text().splitlines()
                  if l[:1] not in ("#", "@")], float)
    return m[:, 0], m[:, 1] * s

def cliffs(a, b):
    n = 0
    a=[float(v) for v in a]; b=[float(v) for v in b]
    for x in a:
        for y in b:
            n += float(x > y) - float(x < y)
    return n / (len(a) * len(b))

def exact_mw_p(a, b):
    """Exact two-sided permutation p on the rank-sum statistic."""
    pool = list(a) + list(b); na = len(a)
    obs = sum(sorted(pool).index(x) for x in a)  # not used; use U below
    def U(x, y):
        return sum((xi > yi) + 0.5 * (xi == yi) for xi in x for yi in y)
    u0 = U(a, b)
    stat0 = abs(u0 - len(a) * len(b) / 2)
    cnt = tot = 0
    for idx in itertools.combinations(range(len(pool)), na):
        g1 = [pool[i] for i in idx]
        g2 = [pool[i] for i in range(len(pool)) if i not in idx]
        if abs(U(g1, g2) - len(g1) * len(g2) / 2) >= stat0 - 1e-12:
            cnt += 1
        tot += 1
    return cnt / tot

# ---------------------------------------------------------------- occupancy
occ, hb, irmsd, buried, quarters = {}, {}, {}, {}, {}
tier1 = {(d["system"], d["replicate"]): d for d in
         json.loads((MD / "analysis_tier1_100ns" / "tier1_all_replicates.json").read_text())}
for s in ALL:
    o, q4 = [], []
    for r in (1, 2, 3):
        t, d = rd(SYS / s / f"run{r}" / "analysis" / "mindist_dyad_prod_full.xvg", 10.0)
        k = t >= EQ
        o.append(100.0 * float((d[k] <= 3.0).mean()))
        tt, dd = t[k], d[k]
        edges = np.linspace(EQ, 100.0, 5)
        q4.append([100.0 * float((dd[(tt >= edges[i]) & (tt < edges[i + 1])] <= 3.0).mean())
                   for i in range(4)])
    occ[s] = o
    quarters[s] = list(np.mean(np.array(q4), axis=0))
    hb[s] = [tier1[(s, r)]["hbonds"]["dyad_occupancy"] for r in (1, 2, 3)]
    irmsd[s] = [tier1[(s, r)]["ligand_internal_rmsd"]["internal_rmsd_A_mean"] for r in (1, 2, 3)]
    buried[s] = [tier1[(s, r)]["buried_sasa"]["buried_fraction_mean"] for r in (1, 2, 3)]

prot = json.loads((MD / "protein_control_prod_full.json").read_text())
bb = {}; flap = {}
for d in prot:
    bb.setdefault(d["system"], []).append(d["backbone_rmsd_A_mean"])
    flap.setdefault(d["system"], []).append(d["flap_rmsf_pub"])

mm = json.loads((MD / "mmgbsa_summary.json").read_text())

def armstat(per_lig, fmt="{:.1f}"):
    out = {}
    for arm, members in (("adapted", ADAPT), ("unadapted", UNAD), ("reference", CLIN)):
        vals = [st.mean(per_lig[s]) for s in members]
        out[arm] = st.mean(vals)
    return out

def block(name, per_lig, dec=1):
    print(f"\n=== {name} ===")
    for s in ALL:
        v = per_lig[s]
        print(f"  {s:14s} {ARM[s]:10s} mean={st.mean(v):8.3f}  reps=" +
              ", ".join(f"{x:.3f}" for x in v))
    a = armstat(per_lig)
    print(f"  ARM MEANS  adapted={a['adapted']:.3f}  unadapted={a['unadapted']:.3f}"
          f"  clinical={a['reference']:.3f}")
    la = [st.mean(per_lig[s]) for s in ADAPT]
    lu = [st.mean(per_lig[s]) for s in UNAD]
    lc = [st.mean(per_lig[s]) for s in CLIN]
    print(f"  adapted vs unadapted: delta={cliffs(la,lu):+.3f} p={exact_mw_p(la,lu):.4f}")
    print(f"  adapted vs clinical : delta={cliffs(la,lc):+.3f} p={exact_mw_p(la,lc):.4f}")
    print(f"  all three pooled   : min adapted={min(la):.3f} max unadapted={max(lu):.3f}"
          f" max clinical={max(lc):.3f}")
    return a

occ_arm = block("DYAD OCCUPANCY (%)", occ)
hb_arm  = block("DYAD H-BOND OCCUPANCY", hb)
ir_arm  = block("LIGAND INTERNAL RMSD (A)", irmsd)
bu_arm  = block("BURIED FRACTION", buried)
bb_arm  = block("BACKBONE RMSD (A)", bb)
fl_arm  = block("FLAP RMSF (A)", flap)

print(f"\n  backbone RMSD span across 30 replicates: "
      f"{min(min(v) for v in bb.values()):.2f}-{max(max(v) for v in bb.values()):.2f} A")

# ------------------------------------------------------------------ quarters
print("\n=== OCCUPANCY BY QUARTER (22.5 ns each, retained window) ===")
for s in ALL:
    q = quarters[s]
    print(f"  {s:14s} {ARM[s]:10s} " + " ".join(f"{x:6.1f}" for x in q) +
          f"   drift={q[3]-q[0]:+6.1f}")
for arm, mem in (("adapted", ADAPT), ("unadapted", UNAD), ("reference", CLIN)):
    dr = [quarters[s][3] - quarters[s][0] for s in mem]
    print(f"  {arm:10s} mean drift {st.mean(dr):+.1f}")
da = [quarters[s][3]-quarters[s][0] for s in ADAPT]
du = [quarters[s][3]-quarters[s][0] for s in UNAD]
print(f"  drift adapted vs unadapted: delta={cliffs(da,du):+.3f} p={exact_mw_p(da,du):.4f}")

# ------------------------------------------------------------------ energies
print("\n=== MM-GBSA / MM-PBSA ===")
gbl = {s: mm[s]["gb"] for s in ALL}
pbl = {s: mm[s]["pb"] for s in ALL}
gb_arm = block("MM-GBSA dE (kcal/mol)", gbl)
pb_arm = block("MM-PBSA dE (kcal/mol)", pbl)
gm = [st.mean(gbl[s]) for s in ALL]; pm = [st.mean(pbl[s]) for s in ALL]
rg = np.argsort(np.argsort(gm)); rp = np.argsort(np.argsort(pm))
rho = np.corrcoef(rg, rp)[0, 1]
print(f"\n  GB vs PB Spearman rho = {rho:+.3f}   mean offset "
      f"{st.mean([p-g for p,g in zip(pm,gm)]):+.2f} kcal/mol")

print("\n=== PER-RESIDUE DECOMPOSITION (dyad, kcal/mol) ===")
print(f"  {'system':14s} {'arm':10s} {'Asp32(34)':>10s} {'Asp228(222)':>12s} {'sum':>8s}")
for s in ALL:
    d = mm[s]["dec"]
    a32 = st.mean(d["34"]); a228 = st.mean(d["222"])
    print(f"  {s:14s} {ARM[s]:10s} {a32:10.2f} {a228:12.2f} {mm[s]['dyad_sum']:8.2f}")
dyad = {s: [mm[s]["dyad_sum"]] for s in ALL}
block("DYAD SUM (kcal/mol)", dyad)
print("\n  Asp228 range by arm:")
for arm, mem in (("adapted", ADAPT), ("unadapted", UNAD), ("reference", CLIN)):
    v = [st.mean(mm[s]["dec"]["222"]) for s in mem]
    print(f"    {arm:10s} {min(v):+.2f} to {max(v):+.2f}")
print("\n  Asp32 range over all ten: "
      f"{min(st.mean(mm[s]['dec']['34']) for s in ALL):+.2f} to "
      f"{max(st.mean(mm[s]['dec']['34']) for s in ALL):+.2f}")
for res, lab in (("73", "Tyr71"), ("74", "Thr72")):
    v = [st.mean(mm[s]["dec"][res]) for s in ALL if res in mm[s]["dec"]]
    print(f"  {lab} (topology {res}) over ten: mean {st.mean(v):+.2f}, "
          f"range {min(v):+.2f} to {max(v):+.2f}")
