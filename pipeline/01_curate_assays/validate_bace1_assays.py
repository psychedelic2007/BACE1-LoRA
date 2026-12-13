#!/usr/bin/env python3
"""Milestone 1: conservative, assay-level BACE1 biochemical dataset curation.

Input: bace1_ic50_ki_classified.csv from the first-pass classifier.
Output: assay decisions, record-level decisions, primary biochemical candidate
records, a prioritised manual review queue/template, a spot-check sample,
and a reproducible JSON report.

The script does NOT validate every assay protocol automatically. Only explicit,
well-supported biochemical assignments are auto-included. Manual judgements
can be entered by assay ID and reapplied consistently to every activity record.

Requirements: Python >= 3.10, pandas.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import random
import re
import sys
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

VERSION = "1.0.0"
BACE1_TARGET = "CHEMBL4822"

ALLOWED_OVERRIDES = {
    "include_biochemical": ("include", "biochemical_cell_free"),
    "exclude_cellular": ("exclude", "cellular_functional"),
    "exclude_dual_or_bace2": ("exclude", "bace2_or_dual_context"),
    "exclude_binding": ("exclude", "binding_only"),
    "exclude_in_vivo": ("exclude", "in_vivo"),
    "exclude_other": ("exclude", "other_nonbiochemical"),
    "exclude_ambiguous": ("exclude", "ambiguous_excluded"),
}

# Known borderline assay from earlier review; require protocol-level confirmation.
FORCE_REVIEW_IDS = {"CHEMBL3386421"}


def rx(pattern: str, text: str) -> bool:
    return re.search(pattern, text, flags=re.IGNORECASE) is not None


def clean(value: object) -> str:
    if value is None or pd.isna(value):
        return ""
    return str(value).strip()


def normalize(text: object) -> str:
    """Normalise Greek letters/whitespace without losing biological meaning."""
    s = clean(text).replace("β", "beta").replace("Β", "Beta")
    s = s.replace("α", "alpha").replace("μ", "u")
    return re.sub(r"\s+", " ", s)


def col_key(text: str) -> str:
    return re.sub(r"[^a-z0-9]+", "", text.lower())


def find_column(df: pd.DataFrame, *aliases: str, required=False) -> str | None:
    lookup = {col_key(c): c for c in df.columns}
    for alias in aliases:
        if col_key(alias) in lookup:
            return lookup[col_key(alias)]
    if required:
        raise ValueError(
            f"Missing required column. Expected one of {aliases};\n"
            f"available columns: {list(df.columns)}"
        )
    return None


def read_csv(path: Path) -> pd.DataFrame:
    # Works for comma, semicolon and tab-delimited ChEMBL exports.
    with path.open("r", encoding="utf-8-sig") as fh:
        head = fh.read(4096)
    import csv
    try:
        separator = csv.Sniffer().sniff(head, delimiters=",;\t").delimiter
    except csv.Error:
        separator = ";" if head.splitlines()[0].count(";") > head.splitlines()[0].count(",") else ","
    return pd.read_csv(path, sep=separator, dtype=str, keep_default_na=False, low_memory=False, encoding="utf-8-sig")


def unique_nonempty(values: pd.Series) -> list[str]:
    return sorted({normalize(x) for x in values if clean(x)}, key=str.lower)


def bool_true(value: object) -> bool:
    return clean(value).lower() in {"true", "1", "yes", "y", "t"}


def classify_assay(assay_id: str, desc: str, bao: str, target_ids: list[str],
                   target_names: list[str], n_description_variants: int) -> dict:
    """Classify based on the actual measurement, not the cell-expression host.

    'Review' means the assay is NOT part of the biochemical training subset.
    'Include' is a conservative automated candidate, not a substitute for
    manual spot checks of assay descriptions and protocols.
    """
    t = normalize(desc)
    evidence = []

    explicit_cell_free = rx(r"\bcell[\s-]?free\b|\bacellular\b|\bcell[\s-]?free\s+enzyme\b", t)
    purified = rx(r"\b(?:affinity[\s-]?purified|purified|isolated\s+(?:recombinant\s+)?enzyme|purified\s+protein)\b", t)
    recombinant = rx(r"\brecombinant\b|\bectodomain\b|\bsoluble\s+BACE1\b", t)
    medium_source = rx(r"\bconditioned\s+medi(?:um|a)\b|\bsecreted\s+(?:into|to)\s+(?:the\s+)?mediu[m]?\b|\bsecreted\s+BACE1\b", t)
    enzymatic_readout = rx(
        r"\bFRET\b|fluorescen(?:t|ce)[\s-]?(?:quench\w*|substrate|based)|"
        r"\bfluorogenic\b|\bchromogenic\b|\bsubstrate\s+cleavage\b|"
        r"\bpeptid(?:e|yl)\s+substrate\b|\benzymatic\s+activit\w*\b|"
        r"\benzyme\s+inhibition\b|\benzyme\s+assay\b|\binhibition\s+of\s+(?:the\s+)?BACE1\s+enzyme\b",
        t,
    )
    cell_assay_explicit = rx(
        r"\bcell[\s-]?based\s+(?:assay|inhibition|screen|activity)\b|"
        r"\bcellular\s+(?:assay|inhibition|activity|potency)\b|"
        r"\bwhole[\s-]?cell\b|\bintact\s+cells?\b|\bliving\s+cells?\b|"
        r"\bin\s+(?:living\s+)?cells\b",
        t,
    )
    # A host-cell name alone is NEVER evidence of an intact-cell activity assay.
    cell_context = rx(
        r"\b(?:HEK[\s-]?293\w*|CHO[\s-]?K?1?|SH[\s-]?SY5Y|H4|"
        r"neuroblastoma|cell\s+line|cells?)\b",
        t,
    )
    live_cell_action = rx(
        r"\bcells?\s+(?:were\s+)?(?:treated|exposed|incubated|dosed)\b|"
        r"\b(?:treated|exposed|incubated|dosed)\s+(?:\w+\s+){0,4}cells?\b|"
        r"\bin\s+(?:APP[\s-]?expressing|transfected|cultured)\s+cells\b",
        t,
    )
    functional_readout = rx(
        r"\b(?:amyloid[\s-]?beta|abeta|a[\s-]?beta)\s*\d*\b.{0,75}"
        r"(?:release|secretion|production|reduction|lowering|levels?|formation)|"
        r"(?:release|secretion|production|reduction|lowering|levels?)\b.{0,75}"
        r"\b(?:amyloid[\s-]?beta|abeta|a[\s-]?beta)\s*\d*\b|"
        r"\bAPP\s+(?:processing|cleavage)\b|\bsAPP[\s-]?beta\b|"
        r"\bbeta[\s-]?CTF\b|\bcellular\s+(?:BACE1|beta[\s-]?secretase)\s+activity\b",
        t,
    )
    # Specific binding-only assay readouts are not inhibition measurements.
    binding_readout = rx(
        r"\bsurface\s+plasmon\s+resonance\b|\bSPR\b|\bthermal\s+shift\b|"
        r"\bbinding\s+affinity\b|\bbinding\s+assay\b|\bdisplacement\s+assay\b|"
        r"\bradioligand\s+binding\b|\bKD\s+(?:determination|measurement)\b",
        t,
    )
    bace2_mentioned = rx(r"\bBACE[\s-]?2\b|\bbeta[\s-]?secretase\s*2\b", t)
    organism = rx(r"\bin\s+vivo\b|\borganism[\s-]?based\b|\b(?:mice|rats)\s+(?:were\s+)?(?:dosed|treated|administered)\b", t)
    bao_cell = rx(r"cell[\s-]?based", bao)
    bao_organism = rx(r"organism[\s-]?based", bao)
    bao_membrane = rx(r"membrane|tissue", bao)

    if explicit_cell_free: evidence.append("explicit_cell_free")
    if purified: evidence.append("purified_enzyme")
    if recombinant: evidence.append("recombinant_or_ectodomain")
    if medium_source: evidence.append("conditioned_medium_as_source")
    if enzymatic_readout: evidence.append("enzymatic_readout")
    if functional_readout: evidence.append("cell_functional_readout")
    if cell_assay_explicit: evidence.append("explicit_intact_cell_assay")
    if live_cell_action: evidence.append("cells_exposed_to_compound")
    if binding_readout: evidence.append("binding_readout")
    if bace2_mentioned: evidence.append("BACE2_mentioned")
    if bao_cell: evidence.append("BAO_cell_based_annotation")
    if bao_organism: evidence.append("BAO_organism_based_annotation")
    if bao_membrane: evidence.append("BAO_membrane_or_tissue_annotation")

    # Cell name does not count; functional readout plus cell system does.
    cellular = cell_assay_explicit or live_cell_action or (functional_readout and cell_context)
    biochemical = explicit_cell_free or (purified and enzymatic_readout) or (
        medium_source and recombinant and enzymatic_readout
    ) or (recombinant and enzymatic_readout and not cellular and not bao_cell)
    source = "unspecified"
    if medium_source and not purified:
        source = "conditioned_medium"
    elif purified:
        source = "purified_enzyme"
    elif recombinant:
        source = "recombinant_unspecified"

    decision, category, reason = "review", "ambiguous", "Description lacks decisive assay-format evidence"
    if assay_id in FORCE_REVIEW_IDS:
        reason = "Borderline example: verify full published assay protocol before inclusion"
        evidence.append("force_protocol_review")
    elif not t:
        reason = "Missing assay description"
    elif n_description_variants > 1:
        reason = "Inconsistent descriptions for the same assay ID"
        evidence.append("inconsistent_assay_descriptions")
    elif target_ids and any(x != BACE1_TARGET for x in target_ids):
        decision, category, reason = "exclude", "target_mismatch", "Non-BACE1 target ChEMBL ID present"
    elif bace2_mentioned:
        # Mention of BACE2 can mean a separate selectivity experiment; never
        # assume a BACE1-specific datum is a true dual-enzyme measurement.
        category, reason = "bace2_context_review", "BACE2 in description: establish enzyme actually measured"
    elif (organism or bao_organism) and biochemical:
        category, reason = "conflicting_evidence", "In-vivo and biochemical signals conflict"
    elif organism or bao_organism:
        decision, category, reason = "exclude", "in_vivo", "In-vivo/organism-level assay"
    elif binding_readout and (biochemical or cellular):
        category, reason = "conflicting_evidence", "Binding and functional/enzymatic signals coexist"
    elif binding_readout:
        decision, category, reason = "exclude", "binding_only", "Binding-oriented readout, not enzyme inhibition"
    elif cellular and biochemical:
        category, reason = "conflicting_evidence", "Explicit cell-free/enzyme evidence and intact-cell evidence coexist"
    elif cellular:
        decision, category, reason = "exclude", "cellular_functional", "Assay measures activity in intact cells"
    elif biochemical and bao_membrane and not explicit_cell_free:
        category, reason = "special_context_review", "Membrane/tissue BAO context requires protocol review"
    elif biochemical:
        decision, category = "include", "biochemical_cell_free"
        reason = "Strong cell-free/enzyme assay evidence; expression-host cell names ignored"
        if bao_cell:
            evidence.append("BAO_description_discordance_resolved")
            reason += "; BAO cell-based label conflicts with explicit biochemical description"
    elif bao_cell:
        category, reason = "ambiguous", "BAO suggests cellular context; description does not identify the measured system"
    elif bao_membrane:
        category, reason = "special_context_review", "Membrane/tissue assay format requires a protocol check"

    return {
        "m1_decision": decision,
        "m1_category": category,
        "m1_enzyme_source": source if category == "biochemical_cell_free" else "not_assigned",
        "m1_method": "automatic",
        "m1_reason": reason,
        "m1_evidence": " | ".join(evidence),
        "m1_bao_discordance": bool(bao_cell and decision == "include"),
    }


def load_overrides(path: Path | None, assay_ids: set[str]) -> dict[str, dict]:
    if path is None:
        return {}
    if not path.is_file():
        raise FileNotFoundError(f"Overrides file not found: {path}")
    overrides_df = read_csv(path)
    id_col = find_column(overrides_df, "Assay ChEMBL ID", "assay_id", required=True)
    decision_col = find_column(overrides_df, "manual_decision", required=True)
    reason_col = find_column(overrides_df, "manual_reason", required=True)
    src_col = find_column(overrides_df, "manual_enzyme_source")
    reviewer_col = find_column(overrides_df, "reviewer")
    output = {}
    for _, row in overrides_df.iterrows():
        aid = clean(row[id_col]).upper()
        decision = clean(row[decision_col]).lower()
        if not decision:
            continue
        if aid not in assay_ids:
            raise ValueError(f"Unknown assay ID in overrides: {aid}")
        if aid in output:
            raise ValueError(f"Multiple nonempty overrides for assay {aid}")
        if decision not in ALLOWED_OVERRIDES:
            raise ValueError(f"Bad manual_decision '{decision}' for {aid}. Use: {sorted(ALLOWED_OVERRIDES)}")
        reason = clean(row[reason_col])
        if len(reason) < 10:
            raise ValueError(f"Manual decision for {aid} requires a specific reason (>=10 characters)")
        source = clean(row[src_col]).lower() if src_col else ""
        if decision == "include_biochemical" and source not in {
            "purified_enzyme", "conditioned_medium", "recombinant_unspecified", "unspecified"
        }:
            raise ValueError(
                f"For included assay {aid}, manual_enzyme_source must be purified_enzyme, "
                "conditioned_medium, recombinant_unspecified, or unspecified"
            )
        output[aid] = {
            "manual_decision": decision,
            "manual_reason": reason,
            "manual_enzyme_source": source,
            "reviewer": clean(row[reviewer_col]) if reviewer_col else "",
        }
    return output


def file_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for buf in iter(lambda: fh.read(1024 * 1024), b""):
            h.update(buf)
    return h.hexdigest()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("input", type=Path, help="bace1_ic50_ki_classified.csv")
    parser.add_argument("--outdir", type=Path, default=Path("bace1_milestone1"))
    parser.add_argument("--overrides", type=Path, help="Previously reviewed override/template CSV")
    parser.add_argument("--priority-min-records", type=int, default=20,
                        help="Unclear assays with >= this many records are high-priority (default 20)")
    parser.add_argument("--spotcheck-size", type=int, default=30)
    parser.add_argument("--finalize", action="store_true",
                        help="Fail unless high-priority review is cleared; does not replace manual spot-check")
    args = parser.parse_args()

    if not args.input.is_file():
        parser.error(f"Input file does not exist: {args.input}")
    if args.priority_min_records < 1 or args.spotcheck_size < 0:
        parser.error("--priority-min-records must be >=1; --spotcheck-size must be >=0")

    df = read_csv(args.input)
    aid_col = find_column(df, "Assay ChEMBL ID", "assay_chembl_id", required=True)
    desc_col = find_column(df, "Assay Description", "assay_description", required=True)
    bao_col = find_column(df, "BAO Label", "bao_label")
    target_col = find_column(df, "Target ChEMBL ID", "target_chembl_id")
    target_name_col = find_column(df, "Target Name", "target_pref_name", "target_name")
    param_col = find_column(df, "Assay Parameters", "assay_parameters")
    cell_col = find_column(df, "Assay Cell Type", "assay_cell_type")
    tissue_col = find_column(df, "Assay Tissue Name", "assay_tissue_name")
    organism_col = find_column(df, "Assay Organism", "assay_organism")
    molecule_col = find_column(df, "Molecule ChEMBL ID", "molecule_chembl_id")
    end_col = find_column(df, "Standard Type", "standard_type")
    old_cat_col = find_column(df, "assay_category")
    old_conf_col = find_column(df, "classification_conflict")

    if df.empty:
        parser.error("Input CSV is empty")
    df[aid_col] = df[aid_col].astype(str).str.strip().str.upper()
    if df[aid_col].eq("").any():
        parser.error("Assay ChEMBL ID contains blank entries; fix those rows before running")
    counts = df[aid_col].value_counts().to_dict()
    overrides = load_overrides(args.overrides, set(counts))

    rows = []
    for assay_id, block in df.groupby(aid_col, sort=True):
        descs = unique_nonempty(block[desc_col])
        desc = " | ".join(descs) if len(descs) > 1 else (descs[0] if descs else "")
        params = unique_nonempty(block[param_col]) if param_col else []
        assay_cells = unique_nonempty(block[cell_col]) if cell_col else []
        assay_tissues = unique_nonempty(block[tissue_col]) if tissue_col else []
        assay_organisms = unique_nonempty(block[organism_col]) if organism_col else []
        baos = unique_nonempty(block[bao_col]) if bao_col else []
        bao = " | ".join(baos)
        target_ids = [x.upper() for x in unique_nonempty(block[target_col])] if target_col else []
        target_names = unique_nonempty(block[target_name_col]) if target_name_col else []
        # Assay Parameters may contain the protocol description; BAO and cell
        # metadata remain contextual, not a decisive assay-format label.
        protocol = " | ".join([desc] + params) if params else desc
        evaluation = classify_assay(assay_id, protocol, bao, target_ids, target_names, len(descs))
        previous_categories = unique_nonempty(block[old_cat_col]) if old_cat_col else []
        old_conflicts = int(block[old_conf_col].map(bool_true).sum()) if old_conf_col else 0

        n = len(block)
        # Focus manual review on assays formerly accepted as biochemical,
        # classifier conflicts, or assays with a substantial record count.
        high_priority = evaluation["m1_decision"] == "review" and (
            n >= args.priority_min_records or old_conflicts > 0
            or "direct_biochemical_BACE1" in previous_categories
        )
        evaluation["m1_review_priority"] = (
            "HIGH" if high_priority else "LOW" if evaluation["m1_decision"] == "review" else "NONE"
        )
        if assay_id in overrides:
            override = overrides[assay_id]
            manual_decision = override["manual_decision"]
            final_decision, final_category = ALLOWED_OVERRIDES[manual_decision]
            if final_decision == "include" and target_ids and any(x != BACE1_TARGET for x in target_ids):
                raise ValueError(f"Manual include for {assay_id} has a non-BACE1 target ID: {target_ids}")
            evaluation.update({
                "m1_decision": final_decision,
                "m1_category": final_category,
                "m1_enzyme_source": override["manual_enzyme_source"] if final_decision == "include" else "not_assigned",
                "m1_method": "manual_override",
                "m1_reason": override["manual_reason"],
                "m1_review_priority": "NONE",
                "m1_reviewer": override["reviewer"],
                "m1_bao_discordance": bool(re.search(r"cell[\s-]?based", bao, re.I) and final_decision == "include"),
            })
        else:
            evaluation["m1_reviewer"] = ""

        row = {
            "Assay ChEMBL ID": assay_id,
            "record_count": n,
            "unique_compounds": block[molecule_col].loc[block[molecule_col].ne("")].nunique() if molecule_col else "",
            "endpoint_types": " | ".join(unique_nonempty(block[end_col])) if end_col else "",
            "Assay Description": desc,
            "Assay Parameters": " | ".join(params),
            "Assay Cell Type": " | ".join(assay_cells),
            "Assay Tissue Name": " | ".join(assay_tissues),
            "Assay Organism": " | ".join(assay_organisms),
            "BAO Label": bao,
            "target_ids": " | ".join(target_ids),
            "target_names": " | ".join(target_names),
            "original_categories": " | ".join(previous_categories),
            "original_conflict_records": old_conflicts,
            **evaluation,
        }
        rows.append(row)

    audit = pd.DataFrame(rows)
    order = {"HIGH": 0, "LOW": 1, "NONE": 2}
    audit["_priority_rank"] = audit["m1_review_priority"].map(order)
    audit = audit.sort_values(["_priority_rank", "record_count", "Assay ChEMBL ID"],
                              ascending=[True, False, True]).drop(columns="_priority_rank")

    reviews = audit.loc[audit["m1_decision"].eq("review")].copy()
    high = reviews.loc[reviews["m1_review_priority"].eq("HIGH")]
    if args.finalize and not high.empty:
        print(f"Cannot finalize: {len(high)} HIGH-priority assays ({high.record_count.sum()} records) need review.",
              file=sys.stderr)
        # Still export so the user can inspect and fix the queue.

    args.outdir.mkdir(parents=True, exist_ok=True)
    audit.to_csv(args.outdir / "assay_decisions.csv", index=False)
    reviews.to_csv(args.outdir / "review_queue.csv", index=False)

    # Import this template on the next run via --overrides after editing.
    template = reviews[["Assay ChEMBL ID", "record_count", "m1_review_priority",
                        "m1_category", "Assay Description", "m1_reason"]].copy()
    template.insert(1, "manual_decision", "")
    template.insert(2, "manual_enzyme_source", "")
    template.insert(3, "manual_reason", "")
    template.insert(4, "reviewer", "")
    template_path = args.outdir / "assay_overrides_template.csv"
    # Never overwrite an override file the researcher has already edited.
    if args.overrides and args.overrides.resolve() == template_path.resolve():
        template_path = args.outdir / "remaining_review_template.csv"
    template.to_csv(template_path, index=False)

    # Deterministic spot-check: top-record assays + random sample, including
    # explicit biochemical assays which contradict their BAO label.
    included = audit.loc[audit["m1_decision"].eq("include")].copy()
    discordant = included.loc[included["m1_bao_discordance"].eq(True)].sort_values("record_count", ascending=False)
    top = included.sort_values("record_count", ascending=False)
    candidates = pd.concat([discordant, top], ignore_index=True).drop_duplicates("Assay ChEMBL ID")
    chosen = candidates.head(min(args.spotcheck_size, len(candidates))).copy()
    if len(chosen) < args.spotcheck_size:
        remaining = included.loc[~included["Assay ChEMBL ID"].isin(chosen["Assay ChEMBL ID"])].copy()
        if not remaining.empty:
            chosen = pd.concat([chosen, remaining.sample(
                n=min(args.spotcheck_size - len(chosen), len(remaining)), random_state=42
            )], ignore_index=True)
    chosen.insert(len(chosen.columns), "manual_spotcheck_agrees", "")
    chosen.insert(len(chosen.columns), "spotcheck_notes", "")
    chosen.to_csv(args.outdir / "auto_inclusion_spotcheck.csv", index=False)

    # Apply EVERY assay-level decision to EVERY activity row (no row drops).
    decision_columns = ["Assay ChEMBL ID", "m1_decision", "m1_category", "m1_enzyme_source",
                        "m1_method", "m1_reason", "m1_evidence", "m1_review_priority", "m1_reviewer"]
    record_decisions = audit[decision_columns].rename(columns={"Assay ChEMBL ID": aid_col})
    # Prevent accidental duplicate columns on reruns.
    df = df.drop(columns=[c for c in record_decisions.columns if c != aid_col and c in df.columns])
    all_records = df.merge(record_decisions, on=aid_col, how="left", validate="many_to_one", sort=False)
    if len(all_records) != len(df) or all_records["m1_decision"].isna().any():
        raise RuntimeError("Row loss or missing assay decision while merging; refusing to export")
    all_records.to_csv(args.outdir / "all_records_with_m1_decisions.csv", index=False)
    selected = all_records.loc[all_records["m1_decision"].eq("include")]
    selected.to_csv(args.outdir / "biochemical_bace1_records.csv", index=False)
    all_records.loc[all_records["m1_decision"].ne("include")].to_csv(
        args.outdir / "excluded_or_pending_records.csv", index=False
    )

    summary = {
        "pipeline": "BACE1 milestone 1 - assay classification",
        "script_version": VERSION,
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "input_file": str(args.input.resolve()),
        "input_sha256": file_sha256(args.input),
        "input_activity_records": len(df),
        "input_assays": len(audit),
        "decision_assays": {k: int(v) for k, v in audit.m1_decision.value_counts().items()},
        "decision_records": {k: int(v) for k, v in all_records.m1_decision.value_counts().items()},
        "included_assays": int(len(included)),
        "included_activity_records": int(len(selected)),
        "manually_overridden_assays": int(audit.m1_method.eq("manual_override").sum()),
        "high_priority_unreviewed_assays": int(len(high)),
        "high_priority_unreviewed_records": int(high.record_count.sum()),
        "low_priority_unreviewed_assays": int(len(reviews) - len(high)),
        "bao_discordant_included_assays": int(included.m1_bao_discordance.sum()),
        "auto_inclusion_spotcheck_assays": int(len(chosen)),
        "ready_for_manual_spotcheck": bool(high.empty),
        "assay_protocols_independently_verified": False,
        "potency_and_molecule_level_quality_filters_applied": False,
        "notes": [
            "All unresolved assays are withheld from the primary biochemical subset.",
            "Automatic inclusion requires strong assay-format evidence; BAO is advisory.",
            "Manual inspection of spot-check assays is necessary before locking the dataset.",
            "IC50/Ki, validity flags, duplicate records and units are not filtered here (Milestone 2).",
        ],
    }
    with (args.outdir / "milestone1_report.json").open("w", encoding="utf-8") as fh:
        json.dump(summary, fh, indent=2)

    print("\n=== BACE1 MILESTONE 1: ASSAY DECISIONS ===")
    print(f"Input: {len(df):,} records across {len(audit):,} assays")
    print(f"Included biochemical: {len(selected):,} records across {len(included):,} assays")
    print(f"Manual override decisions: {summary['manually_overridden_assays']:,} assays")
    print(f"Pending: {len(reviews):,} assays ({int(reviews.record_count.sum()):,} records)")
    print(f"High-priority pending: {len(high):,} assays ({int(high.record_count.sum()):,} records)")
    print(f"BAO-discordant biochemical assays retained: {summary['bao_discordant_included_assays']:,}")
    print(f"Outputs: {args.outdir.resolve()}")
    print("This is a conservative biochemical subset, not yet a fully validated assay annotation.")
    if args.finalize and not high.empty:
        sys.exit(2)
    if args.finalize:
        print("High-priority review cleared. Complete manual spot-check before freezing v1.0.")


if __name__ == "__main__":
    main()
