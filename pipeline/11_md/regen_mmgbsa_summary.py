#!/usr/bin/env python3
"""Rebuild mmgbsa_summary.json from the gmx_MMPBSA outputs.

Verified against the Nov-29 eight-system file before being extended to ten.
Reads only FINAL.dat (GB and PB delta totals) and DECOMP.dat (GB per-residue
DELTAS, Total Energy Decomposition, TOTAL Avg. column).
"""

import os as _os
BACE1_ROOT = _os.environ.get("BACE1_ROOT")
if not BACE1_ROOT:
    raise SystemExit(
        "Set BACE1_ROOT to the directory holding the pipeline's outputs.\n"
        "  export BACE1_ROOT=/path/to/your/bace1-workdir\n"
        "See the README, section 'Where the data lives'.")

import json, re, sys, csv
from pathlib import Path

MD = Path(_os.path.join(BACE1_ROOT, "bace1_md"))
ARM_OF = {
    "lora_0040": "adapted", "lora_0117": "adapted", "lora_0342": "adapted",
    "pre_0080": "unadapted", "pre_0385": "unadapted", "pre_0452": "unadapted",
    "atabecestat": "reference", "lanabecestat": "reference",
    "verubecestat": "reference", "elenbecestat": "reference",
}
ORDER = ["lora_0040", "lora_0117", "lora_0342", "pre_0080", "pre_0385",
         "pre_0452", "atabecestat", "lanabecestat", "verubecestat",
         "elenbecestat"]


def delta_total(final_dat):
    """ΔTOTAL (kcal/mol) from the 'Delta (Complex - Receptor - Ligand)' block."""
    txt = final_dat.read_text(encoding="utf-8", errors="replace")
    i = txt.find("Delta (Complex - Receptor - Ligand)")
    if i < 0:
        raise ValueError(f"no delta block in {final_dat}")
    m = re.search(r"^ΔTOTAL\s+(-?\d+\.?\d*)", txt[i:], re.M)
    if not m:
        raise ValueError(f"no dTOTAL in {final_dat}")
    return float(m.group(1))


def decomp_deltas(decomp_dat):
    """{resnum: TOTAL Avg.} from the GB DELTAS 'Total Energy Decomposition'."""
    lines = decomp_dat.read_text(encoding="utf-8", errors="replace").splitlines()
    try:
        i = next(n for n, L in enumerate(lines) if L.startswith("DELTAS:"))
    except StopIteration:
        raise ValueError(f"no DELTAS in {decomp_dat}")
    # header rows at i+1 (section), i+2 (groups), i+3 (sub-labels)
    out = {}
    for L in lines[i + 4:]:
        if not L.strip():
            break
        if L.startswith(("Sidechain", "Backbone", "Total")):
            break
        row = next(csv.reader([L]))
        tag = row[0]
        if not re.match(r"^[RL]:", tag):
            continue
        resnum = int(tag.split(":")[-1])
        out[resnum] = float(row[16])   # TOTAL Avg.
    return out


def main():
    summary = {}
    for s in ORDER:
        gb, pb, dec = [], [], {}
        for r in (1, 2, 3):
            gdir = MD / "analysis_mmgbsa" / f"{s}_run{r}"
            pdir = MD / "analysis_mmpbsa" / f"{s}_run{r}"
            gb.append(delta_total(gdir / "FINAL.dat"))
            pb.append(delta_total(pdir / "FINAL.dat"))
            for res, v in decomp_deltas(gdir / "DECOMP.dat").items():
                dec.setdefault(res, []).append(v)
        # Topology numbering is sequential over the modelled chain, so the
        # catalytic dyad Asp32/Asp228 are residues 34 (ASH, protonated) and
        # 222 (ASP, deprotonated); the ligand is residue 380 (MOL).
        d32 = dec.get(34, []) or [0.0]
        d228 = dec.get(222, []) or [0.0]
        dyad = sum(d32) / len(d32) + sum(d228) / len(d228)
        summary[s] = dict(arm=ARM_OF[s], gb=gb, pb=pb,
                          dyad_sum=round(dyad, 6),
                          dec={str(k): v for k, v in sorted(dec.items())})
    return summary


if __name__ == "__main__":
    new = main()
    old = json.loads((MD / "mmgbsa_summary.json").read_text())
    bad = 0
    for s in old:
        for key in ("gb", "pb"):
            a = [round(x, 2) for x in old[s][key]]
            b = [round(x, 2) for x in new[s][key]]
            if a != b:
                print(f"MISMATCH {s}.{key}: old={a} new={b}"); bad += 1
        if round(old[s]["dyad_sum"], 3) != round(new[s]["dyad_sum"], 3):
            print(f"MISMATCH {s}.dyad_sum: old={old[s]['dyad_sum']:.4f} "
                  f"new={new[s]['dyad_sum']:.4f}"); bad += 1
        for res in old[s]["dec"]:
            a = [round(x, 3) for x in old[s]["dec"][res]]
            b = [round(x, 3) for x in new[s]["dec"].get(res, [])]
            if a != b:
                print(f"MISMATCH {s}.dec[{res}]: old={a} new={b}"); bad += 1
    print(f"\nverified {len(old)} legacy systems, {bad} mismatches")
    if len(sys.argv) > 1 and sys.argv[1] == "--write" and bad == 0:
        (MD / "mmgbsa_summary.json").write_text(json.dumps(new, indent=1))
        print("wrote mmgbsa_summary.json with", len(new), "systems")
