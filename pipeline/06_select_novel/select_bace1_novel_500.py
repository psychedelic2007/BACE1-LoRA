#!/usr/bin/env python3
"""Reproducible 2D selection of novel BACE1-targeted generated molecules.

This is a pre-docking filter, not binding/stability/synthesis validation.
All novelty claims are strictly relative to the supplied frozen M2 datasets.

Dependencies: pandas, numpy, rdkit. No network calls.
"""
import argparse
import csv
import hashlib
import json
import math
import random
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import pandas as pd
import rdkit
from rdkit import Chem, RDLogger
from rdkit.Chem import AllChem, Descriptors, Lipinski, Crippen, rdMolDescriptors
from rdkit.Chem.FilterCatalog import FilterCatalog, FilterCatalogParams
from rdkit.Chem.MolStandardize import rdMolStandardize
from rdkit.Chem.Scaffolds import MurckoScaffold

RDLogger.DisableLog("rdApp.error")
RDLogger.DisableLog("rdApp.warning")

ELEMENTS = {"C", "N", "O", "S", "P", "F", "Cl", "Br", "I"}
SOURCE_COLUMNS = ("canonical_smiles", "extracted_smiles", "smiles", "SMILES")


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def clean_text(x):
    if x is None or pd.isna(x):
        return ""
    return str(x).strip()


def no_stereo_smiles(mol):
    copy = Chem.Mol(mol)
    Chem.RemoveStereochemistry(copy)
    return Chem.MolToSmiles(copy, canonical=True, isomericSmiles=False)


def tautomer_key(mol, enumerator):
    copy = Chem.Mol(mol)
    Chem.RemoveStereochemistry(copy)
    try:
        copy = enumerator.Canonicalize(copy)
        return Chem.MolToSmiles(copy, canonical=True, isomericSmiles=False)
    except Exception:
        return no_stereo_smiles(mol)


def describe_mol(mol):
    rings = mol.GetRingInfo().NumRings()
    charge = sum(a.GetFormalCharge() for a in mol.GetAtoms())
    scaffold = MurckoScaffold.MurckoScaffoldSmiles(mol=mol, includeChirality=False)
    return {
        "molecular_weight": round(Descriptors.MolWt(mol), 3),
        "logp": round(Crippen.MolLogP(mol), 3),
        "tpsa": round(rdMolDescriptors.CalcTPSA(mol), 3),
        "hbd": Lipinski.NumHDonors(mol),
        "hba": Lipinski.NumHAcceptors(mol),
        "rotatable_bonds": Lipinski.NumRotatableBonds(mol),
        "heavy_atoms": mol.GetNumHeavyAtoms(),
        "formal_charge": charge,
        "rings": rings,
        "scaffold_no_stereo": scaffold,
        "scaffold_is_acyclic": not bool(scaffold),
        "bridgehead_atoms": rdMolDescriptors.CalcNumBridgeheadAtoms(mol),
        "spiro_atoms": rdMolDescriptors.CalcNumSpiroAtoms(mol),
    }


def make_filter_catalog(label):
    p = FilterCatalogParams()
    p.AddCatalog(getattr(FilterCatalogParams.FilterCatalogs, label))
    return FilterCatalog(p)


def catalog_hits(catalog, mol):
    return sorted({m.GetDescription() for m in catalog.GetMatches(mol)})


def get_reference(data_dir, enumerator):
    keys = set()
    connectivity = set()
    scaffolds = set()
    counts = {}
    hashes = {}
    for split in ("train", "val", "test"):
        path = data_dir / f"bace1_{split}.csv"
        if not path.exists():
            raise FileNotFoundError(f"Missing required frozen reference: {path}")
        hashes[split] = sha256(path)
        df = pd.read_csv(path)
        if "canonical_smiles" not in df:
            raise ValueError(f"No canonical_smiles column in {path}")
        counts[split] = len(df)
        for smi in df["canonical_smiles"].dropna():
            mol = Chem.MolFromSmiles(str(smi))
            if mol is None:
                raise ValueError(f"Invalid reference SMILES in {path}: {str(smi)[:60]}")
            connectivity.add(no_stereo_smiles(mol))
            keys.add(tautomer_key(mol, enumerator))
            scaffolds.add(MurckoScaffold.MurckoScaffoldSmiles(mol=mol, includeChirality=False))
    return keys, connectivity, scaffolds, counts, hashes


def geometry_check(smiles, seed, nconfs, max_planarity=0.20):
    """Preliminary ETKDG/MMFF conformer *feasibility* only (not a docking pose).

    This does not determine pKa, tautomer states, synthesizeability, ligand stability
    in solvent, or whether ligand can enter / bind to an actual protein pocket.
    """
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return {"geometry_status": "parse_failed"}
    mol = Chem.AddHs(mol)
    if not AllChem.MMFFHasAllMoleculeParams(mol):
        return {"geometry_status": "mmff_parameters_unavailable"}
    params = AllChem.ETKDGv3()
    params.randomSeed = int(seed) % 2147483647 or 1
    params.numThreads = 1
    params.pruneRmsThresh = 0.35
    params.maxIterations = 100
    try:
        confids = list(AllChem.EmbedMultipleConfs(mol, numConfs=nconfs, params=params))
        if not confids:
            return {"geometry_status": "embedding_failed"}
        optimized = AllChem.MMFFOptimizeMoleculeConfs(mol, numThreads=1, maxIters=500)
        options = []
        for conf_id, (status, energy) in zip(confids, optimized):
            if status not in (0, 1) or not math.isfinite(energy):
                continue
            options.append((float(energy), conf_id, int(status)))
        if not options:
            return {"geometry_status": "mmff_failed"}
        # Prefer a converged conformer over one that stopped at iteration limit.
        options.sort(key=lambda x: (x[2] != 0, x[0]))
        energy, cid, conv_status = options[0]
        coords = np.asarray(mol.GetConformer(cid).GetPositions(), dtype=float)
        ring_info = mol.GetRingInfo().AtomRings()
        max_rms = 0.0
        for ring in ring_info:
            if len(ring) < 5 or not all(mol.GetAtomWithIdx(i).GetIsAromatic() for i in ring):
                continue
            points = coords[np.asarray(ring, dtype=int)]
            centered = points - points.mean(axis=0)
            _u, _s, vh = np.linalg.svd(centered, full_matrices=False)
            normal = vh[-1]
            rms = float(np.sqrt(np.mean((centered @ normal) ** 2)))
            max_rms = max(max_rms, rms)
        # Severe overlaps: heavy atoms not 1 or 2 bonds apart.
        no_h = [a.GetIdx() for a in mol.GetAtoms() if a.GetAtomicNum() > 1]
        graph_dist = Chem.GetDistanceMatrix(mol)
        min_nonlocal = float("inf")
        for i, ai in enumerate(no_h):
            for aj in no_h[i + 1:]:
                if graph_dist[ai, aj] > 2:
                    min_nonlocal = min(min_nonlocal, float(np.linalg.norm(coords[ai] - coords[aj])))
        result = {
            "mmff_conformer_energy": round(energy, 3),
            "mmff_optimized": conv_status == 0,
            "aromatic_ring_planarity_rms_max_angstrom": round(max_rms, 4),
            "minimum_nonlocal_heavy_atom_distance_angstrom": None if math.isinf(min_nonlocal) else round(min_nonlocal, 3),
            "conformers_embedded": len(confids),
        }
        if conv_status != 0:
            result["geometry_status"] = "mmff_not_converged"
        elif max_rms > max_planarity:
            result["geometry_status"] = "aromatic_planarity_flag"
        elif min_nonlocal < 1.25:
            result["geometry_status"] = "severe_heavy_atom_clash"
        else:
            result["geometry_status"] = "precheck_pass"
        return result
    except Exception as e:
        return {"geometry_status": "geometry_exception", "geometry_error": str(e)[:150]}


def screen_input(csv_path, reference_keys, reference_connectivity, reference_scaffolds,
                 args, tautomerizer, brenk, pains):
    df = pd.read_csv(csv_path, low_memory=False)
    if "model" in df.columns and df["model"].astype(str).nunique() > 1:
        # The raw generation file has no model column. A combined descriptor file can be used too.
        df = df.loc[df["model"].astype(str).eq(args.model_name)].copy()
    smi_col = next((c for c in SOURCE_COLUMNS if c in df.columns), None)
    if smi_col is None:
        raise ValueError(f"No SMILES column found in {csv_path}. Columns: {df.columns.tolist()}")
    all_rows = []
    surviving = {}
    for index, r in df.iterrows():
        raw = clean_text(r[smi_col])
        orig_id = clean_text(r.get("generation_id", index))
        record = {"source_generation_id": orig_id, "source_row": int(index), "input_smiles": raw}
        reject = []
        if "status" in r and clean_text(r["status"]).lower() not in ("ok", "valid"):
            reject.append("generation_status_not_valid")
        if not raw:
            reject.append("missing_smiles")
        mol = Chem.MolFromSmiles(raw) if raw else None
        if mol is None:
            reject.append("invalid_2d_smiles")
            record["rejection_reasons"] = ";".join(sorted(set(reject)))
            all_rows.append(record)
            continue
        iso = Chem.MolToSmiles(mol, canonical=True, isomericSmiles=True)
        conn = no_stereo_smiles(mol)
        taut_key = tautomer_key(mol, tautomerizer)
        record.update({"canonical_smiles": iso, "connectivity_smiles": conn, "tautomer_connectivity_key": taut_key})
        desc = describe_mol(mol)
        record.update(desc)
        if conn in reference_connectivity or taut_key in reference_keys:
            reject.append("known_in_frozen_m2_reference_including_stereo_tautomers")
        if len(Chem.GetMolFrags(mol)) != 1:
            reject.append("multiple_disconnected_fragments_or_salt")
        if any(a.GetSymbol() not in ELEMENTS for a in mol.GetAtoms()):
            reject.append("unsupported_elements")
        if any(a.GetNumRadicalElectrons() > 0 for a in mol.GetAtoms()):
            reject.append("radical_atom")
        if any(a.GetIsotope() for a in mol.GetAtoms()):
            reject.append("isotopic_label")
        if abs(desc["formal_charge"]) > 1:
            reject.append("multiple_net_charges")
        if not args.min_mw <= desc["molecular_weight"] <= args.max_mw:
            reject.append("molecular_weight_outside_window")
        if not args.min_logp <= desc["logp"] <= args.max_logp:
            reject.append("logp_outside_window")
        if desc["tpsa"] > args.max_tpsa:
            reject.append("tpsa_above_window")
        if desc["hbd"] > args.max_hbd or desc["hba"] > args.max_hba:
            reject.append("hbond_counts_above_window")
        if desc["rotatable_bonds"] > args.max_rot or desc["rings"] > args.max_rings:
            reject.append("flexibility_or_ring_count_above_window")
        if desc["heavy_atoms"] > args.max_heavy_atoms:
            reject.append("heavy_atoms_above_limit")
        # Alerts are *heuristics*, not proof that a molecule is unstable.
        brenk_alerts = catalog_hits(brenk, mol)
        pains_alerts = catalog_hits(pains, mol)
        record["brenk_alerts"] = "|".join(brenk_alerts)
        record["pains_alerts"] = "|".join(pains_alerts)
        if args.reject_brenk and brenk_alerts:
            reject.append("BRENK_structural_alert")
        if args.reject_pains and pains_alerts:
            reject.append("PAINS_structural_alert")
        record["new_scaffold_relative_to_m2"] = bool(desc["scaffold_no_stereo"] and desc["scaffold_no_stereo"] not in reference_scaffolds)
        record["needs_charge_state_review"] = desc["formal_charge"] != 0
        record["rejection_reasons"] = ";".join(sorted(set(reject)))
        all_rows.append(record)
        if not reject:
            # One representative per canonical tautomer/connectivity group to avoid
            # repeated stereo variants and obvious tautomer-only variants.
            if taut_key not in surviving:
                surviving[taut_key] = record
    return all_rows, list(surviving.values())


def deterministic_round_robin(records, seed):
    rng = random.Random(seed)
    buckets = defaultdict(list)
    for row in records:
        # All acyclic molecules belong to the same bin, avoiding dominance by uninformative empty scaffolds.
        buckets[row["scaffold_no_stereo"] or "__ACYCLIC__"].append(row)
    bucket_keys = list(buckets)
    rng.shuffle(bucket_keys)
    for key in bucket_keys:
        rng.shuffle(buckets[key])
    ordered = []
    while any(buckets.values()):
        for key in bucket_keys:
            if buckets[key]:
                ordered.append(buckets[key].pop())
    return ordered


def select_n(records, n, seed, do_3d, conformers, cached_qc=None):
    ordered = deterministic_round_robin(records, seed)
    selected = []
    geometry_rejected = []
    for position, row in enumerate(ordered):
        if len(selected) >= n:
            break
        item = dict(row)
        if do_3d:
            if cached_qc is not None and item["canonical_smiles"] in cached_qc:
                qc = cached_qc[item["canonical_smiles"]]
            else:
                # Stable seed independent of Python's randomised hash() implementation.
                hs = hashlib.sha256(item["canonical_smiles"].encode()).hexdigest()
                conf_seed = ((int(hs[:8], 16) + seed) % 2147483646) + 1
                qc = geometry_check(item["canonical_smiles"], conf_seed, conformers)
                if cached_qc is not None:
                    cached_qc[item["canonical_smiles"]] = qc
            item.update(qc)
            if qc["geometry_status"] != "precheck_pass":
                item["rejection_reasons"] = qc["geometry_status"]
                geometry_rejected.append(item)
                continue
        selected.append(item)
    return selected, geometry_rejected


def save_csv(path, data, fields=None):
    pd.DataFrame(data, columns=fields).to_csv(path, index=False)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    parser.add_argument("--input", required=True, type=Path, help="e10 adapted_generated.csv (or a model-filtered descriptor CSV)")
    parser.add_argument("--reference-dir", required=True, type=Path, help="Frozen bace1_milestone2 folder")
    parser.add_argument("--outdir", required=True, type=Path)
    parser.add_argument("--n", type=int, default=500)
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--model-name", default="bace1_lora", help="For mixed-model descriptor inputs only")
    parser.add_argument("--min-mw", type=float, default=250)
    parser.add_argument("--max-mw", type=float, default=600)
    parser.add_argument("--min-logp", type=float, default=-1)
    parser.add_argument("--max-logp", type=float, default=5)
    parser.add_argument("--max-tpsa", type=float, default=160)
    parser.add_argument("--max-hbd", type=int, default=5)
    parser.add_argument("--max-hba", type=int, default=11)
    parser.add_argument("--max-rot", type=int, default=12)
    parser.add_argument("--max-rings", type=int, default=7)
    parser.add_argument("--max-heavy-atoms", type=int, default=55)
    parser.add_argument("--keep-brenk-alerts", action="store_true", help="Flag but do not exclude BRENK (not recommended for strict first pass)")
    parser.add_argument("--keep-pains-alerts", action="store_true", help="Flag but do not exclude PAINS")
    parser.add_argument("--precheck-3d", action="store_true", help="Optional: slow ETKDG/MMFF feasibility screen; 3D preparation comes later")
    parser.add_argument("--conformers", type=int, default=2, help="Independent ETKDG conformers per candidate for geometry feasibility")
    args = parser.parse_args()
    if args.n < 1 or args.conformers < 1:
        parser.error("--n and --conformers must be >= 1")
    args.reject_brenk = not args.keep_brenk_alerts
    args.reject_pains = not args.keep_pains_alerts
    args.outdir.mkdir(parents=True, exist_ok=True)
    enum = rdMolStandardize.TautomerEnumerator()
    enum.SetMaxTautomers(24)
    enum.SetMaxTransforms(48)
    reference_keys, reference_connectivity, reference_scaffolds, ref_counts, ref_hashes = get_reference(args.reference_dir, enum)
    brenk = make_filter_catalog("BRENK")
    pains = make_filter_catalog("PAINS")
    all_records, pool = screen_input(args.input, reference_keys, reference_connectivity, reference_scaffolds, args, enum, brenk, pains)
    save_csv(args.outdir / "screening_audit_all.csv", all_records)
    save_csv(args.outdir / "screened_eligible_pool.csv", pool)
    qc_cache = {}
    selected, geometry_rejected = select_n(pool, args.n, args.seed, args.precheck_3d, args.conformers, qc_cache)
    label = "LORA" if "lora" in args.model_name.lower() else ("PRETRAINED" if "pretrain" in args.model_name.lower() else args.model_name.upper())
    for i, row in enumerate(selected, start=1):
        row["candidate_id"] = f"BACE1_{label}_{i:04d}"
    columns = ["candidate_id", "canonical_smiles", "source_generation_id", "connectivity_smiles",
               "tautomer_connectivity_key", "scaffold_no_stereo", "new_scaffold_relative_to_m2",
               "molecular_weight", "logp", "tpsa", "hbd", "hba", "rotatable_bonds",
               "heavy_atoms", "formal_charge", "needs_charge_state_review", "rings",
               "bridgehead_atoms", "spiro_atoms", "brenk_alerts", "pains_alerts"]
    if args.precheck_3d:
        columns += ["geometry_status", "conformers_embedded", "mmff_optimized", "mmff_conformer_energy",
                    "aromatic_ring_planarity_rms_max_angstrom", "minimum_nonlocal_heavy_atom_distance_angstrom"]
    save_csv(args.outdir / "selected_500.csv", selected, columns)
    save_csv(args.outdir / "geometry_rejected.csv", geometry_rejected)
    with (args.outdir / "selected_500.smi").open("w") as f:
        for row in selected:
            f.write(f"{row['canonical_smiles']}\t{row['candidate_id']}\n")
    save_csv(args.outdir / "charged_selected.csv", [r for r in selected if r["needs_charge_state_review"]])
    rejected_counts = Counter()
    for row in all_records:
        rejected_counts.update(row.get("rejection_reasons", "").split(";") if row.get("rejection_reasons") else [])
    protocol_path = args.input.parent / "generation_protocol.json"
    try:
        protocol = json.loads(protocol_path.read_text()) if protocol_path.exists() else None
    except Exception as e:
        raise ValueError(f"Cannot parse generation_protocol.json: {e}") from e
    report = {
        "source_generation_protocol": protocol,
        "source_generation_protocol_sha256": sha256(protocol_path) if protocol_path.exists() else None,
        "purpose": "Pre-docking molecule selection, not a binding or stability prediction",
        "requested": args.n,
        "selected": len(selected),
        "input_rows": len(all_records),
        "passed_2d_screen_unique_connectivity": len(pool),
        "geometry_precheck_enabled": args.precheck_3d,
        "geometry_failed_among_attempted": len(geometry_rejected),
        "new_scaffolds_selected": len({r["scaffold_no_stereo"] for r in selected if r["new_scaffold_relative_to_m2"]}),
        "selected_unique_connectivity": len({r["connectivity_smiles"] for r in selected}),
        "selected_unique_scaffolds": len({r["scaffold_no_stereo"] for r in selected if r["scaffold_no_stereo"]}),
        "selected_with_nonzero_formal_charge": sum(r["needs_charge_state_review"] for r in selected),
        "rejection_counts_nonexclusive": dict(rejected_counts),
        "frozen_reference_sizes": ref_counts,
        "frozen_reference_sha256": ref_hashes,
        "input_sha256": sha256(args.input),
        "rdkit_version": rdkit.__version__,
        "selection_seed": args.seed,
        "selection_method": "seeded_random_scaffold_round_robin_without_replacement",
        "thresholds": {k: getattr(args, k) for k in ("min_mw", "max_mw", "min_logp", "max_logp", "max_tpsa", "max_hbd", "max_hba", "max_rot", "max_rings", "max_heavy_atoms")},
        "exclude_BRENK": args.reject_brenk,
        "exclude_PAINS": args.reject_pains,
        "notes": [
            "Novel means absent from frozen train+val+test by stereo-independent connectivity, with an additional bounded (24 tautomer / 48 transform) canonical-tautomer check. This is NOT proof of global novelty or exhaustive chemical-equivalence checking.",
            "PAINS/BRENK are conservative substructure alerts and do not prove a compound is toxic or unsynthesizable.",
            "SMILES charge/state is not necessarily the dominant protonation state at BACE1 assay pH. Determine protomers and counterions during ligand preparation.",
            "Precheck tests whether at least one MMFF-minimized conformer has acceptable aromatic-ring planarity and no severe heavy-atom overlaps. It is NOT a thermodynamic stability, synthesizability, docking pose, binding, or pocket-entry test.",
            "For fair binding comparisons, independently select a baseline cohort with IDENTICAL screening settings and document the descriptor and scaffold distributions before comparing docking scores.",
        ],
    }
    (args.outdir / "selection_report.json").write_text(json.dumps(report, indent=2) + "\n")
    print(f"Generated rows: {len(all_records)}; strict 2D eligible unique tautomer/connectivity representatives: {len(pool)}")
    print(f"Selected: {len(selected)}/{args.n}; 3D precheck rejects during selection: {len(geometry_rejected)}")
    print(f"New scaffolds selected: {report['new_scaffolds_selected']} ; nonzero charges: {report['selected_with_nonzero_formal_charge']}")
    print(f"Outputs: {args.outdir}")
    if len(selected) < args.n:
        print("WARNING: Fewer than requested passed all checks. No unsafe molecules were added to fill quota.")
        print("Inspect selection_report.json and screening_audit_all.csv before adjusting thresholds.")


if __name__ == "__main__":
    main()
