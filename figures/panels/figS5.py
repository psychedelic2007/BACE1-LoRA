#!/usr/bin/env python3
"""Fig. S5 - Tanimoto similarity of the 200-molecule cohorts to the clinical BACE1 inhibitors.

Rows are the 200 randomly sampled molecules per arm (the same `*_sample`
cohorts used in analyze_chembl_tanimoto.py), columns are the four clinical
BACE1 inhibitors in reference.csv. Rows are sorted by their maximum similarity
to any inhibitor; both panels share one colour scale. ECFP4 (Morgan r=2, 2048
bits), as everywhere else in the project.

Diversity and novelty are printed under each panel so that "closer to the
clinical chemotype" is read next to "not a copy of anything".
"""

import os as _os
BACE1_ROOT = _os.environ.get("BACE1_ROOT")
if not BACE1_ROOT:
    raise SystemExit(
        "Set BACE1_ROOT to the directory holding the pipeline's outputs.\n"
        "  export BACE1_ROOT=/path/to/your/bace1-workdir\n"
        "See the README, section 'Where the data lives'.")

import itertools
import os

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import LinearSegmentedColormap
from rdkit import Chem, DataStructs, RDLogger
from rdkit.Chem import rdFingerprintGenerator

import panelstyle as S

RDLogger.DisableLog("rdApp.*")
S.apply_style()
ROOT = os.path.abspath(os.path.join(S.HERE, "..", ".."))
WORK = _os.environ.get("BACE1_ROOT") or ROOT
gen = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)


def fps(smis):
    return [gen.GetFingerprint(Chem.MolFromSmiles(s)) for s in smis]


tan = pd.read_csv(os.path.join(WORK, "bace1_tanimoto_chembl", "per_molecule_tanimoto.csv"))
ref = pd.read_csv(os.path.join(WORK, "reference.csv"))
ref = ref[ref.max_phase.notna()]            # drop the 8AP crystal fragment
drugs = list(ref.candidate_id)
dfp = fps(ref.canonical_smiles)

arms = [("pretrained_sample", "unadapted", "Pretrained DrugGPT"),
        ("lora_sample", "adapted", "LoRA-adapted DrugGPT")]
cmap = LinearSegmentedColormap.from_list("clin", ["#FFFFFF", "#8FD3BC", "#009E73", "#00382A"])

res = {}
for q, key, _ in arms:
    d = tan[tan["query"] == q]
    assert len(d) == 200
    f = fps(d.smiles)
    M = np.array([DataStructs.BulkTanimotoSimilarity(x, dfp) for x in f])
    pw = [DataStructs.TanimotoSimilarity(a, b) for a, b in itertools.combinations(f, 2)]
    res[q] = dict(M=M[np.argsort(-M.max(1))], max=M.max(1),
                  div=float(np.mean(pw)),
                  uniq=len(set(d.smiles)),
                  train=float(d.in_chembl_train.astype(str).str.lower().eq("true").mean()),
                  nn=float(d.maxT_chembl_train.median()))

fig, axes = plt.subplots(1, 2, figsize=(7.2, 4.9), sharey=True)
for ax, (q, key, title) in zip(axes, arms):
    r = res[q]
    im = ax.imshow(r["M"], aspect="auto", cmap=cmap, vmin=0, vmax=0.6,
                   interpolation="nearest")
    ax.set_xticks(range(len(drugs)))
    ax.set_xticklabels([d.capitalize() for d in drugs], rotation=35, ha="right", fontsize=7.5)
    ax.grid(False)
    for s in ax.spines.values():
        s.set_visible(False)
    ax.set_title(title, color=S.INK, fontsize=9.5, loc="left")
    ax.plot([0.0, 0.14], [1.015, 1.015], transform=ax.transAxes, color=S.ARM[key],
            lw=3, clip_on=False, solid_capstyle="butt")
    ax.text(0.5, -0.30, f"median best match {np.median(r['max']):.2f}  ·  "
            f"max {r['max'].max():.2f}\n"
            f"diversity: mean pairwise T = {r['div']:.2f}  ·  {r['uniq']}/200 unique\n"
            f"novelty: {100*(1-r['train']):.0f}% not in ChEMBL train set "
            f"(median NN T = {r['nn']:.2f})",
            transform=ax.transAxes, ha="center", va="top", fontsize=6.6,
            color=S.INK, linespacing=1.6)
axes[0].set_ylabel("200 generated molecules, sorted by best match")
axes[0].set_yticks([0, 49, 99, 149, 199])
axes[0].set_yticklabels(["1", "50", "100", "150", "200"])
cax = fig.add_axes([0.905, 0.42, 0.014, 0.44])
cb = fig.colorbar(im, cax=cax, extend="max")
cb.set_label("Tanimoto similarity (ECFP4)")
cb.outline.set_visible(False)
fig.suptitle("Similarity to clinical BACE1 inhibitors", x=0.01, ha="left",
             fontsize=10.5, fontweight="bold")
fig.subplots_adjust(left=0.09, right=0.88, top=0.86, bottom=0.30, wspace=0.08)
S.save(fig, "figS5")
for q, r in res.items():
    print(q, {k: (round(v, 3) if np.isscalar(v) else None) for k, v in r.items() if k != "M"},
          "mean per drug", r["M"].mean(0).round(3))
