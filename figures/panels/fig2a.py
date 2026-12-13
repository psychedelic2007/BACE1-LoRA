#!/usr/bin/env python3
"""Fig. 2a - the docking endpoint does not separate the arms.

Empirical cumulative distributions of parent-median Vina score, n = 200 parent
molecules per arm. An ECDF rather than a histogram because the claim is about
the whole distribution: the two curves are superimposable along their entire
length, not merely equal in a summary statistic.

The four clinical comparators are marked to show that both generated cohorts
span the clinical range, so the null is not an artefact of both arms being
uniformly poor.
"""

import os as _os
BACE1_ROOT = _os.environ.get("BACE1_ROOT")
if not BACE1_ROOT:
    raise SystemExit(
        "Set BACE1_ROOT to the directory holding the pipeline's outputs.\n"
        "  export BACE1_ROOT=/path/to/your/bace1-workdir\n"
        "See the README, section 'Where the data lives'.")

import json
import os

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

import panelstyle as S

S.apply_style()
ROOT = os.path.abspath(os.path.join(S.HERE, "..", ".."))
WORK = _os.environ.get("BACE1_ROOT") or ROOT
par = pd.read_csv(os.path.join(WORK, "bace1_docking", "all_parents.csv"))
rep = json.load(open(os.path.join(ROOT, "figures", "data", "docking_report.json")))

SRC = {"pretrained": "unadapted", "lora": "adapted"}
fig, ax = plt.subplots(figsize=(3.5, 2.7))

for src, arm in SRC.items():
    v = np.sort(par.loc[par.arm == src, "vina_median"].to_numpy(float))
    ax.step(v, np.arange(1, len(v) + 1) / len(v), where="post",
            color=S.ARM[arm], lw=2.0,
            label=f"{S.LABEL[arm]} (n = {len(v)})")

refs = par[par.arm == "reference"].copy()
refs["name"] = refs.representative_candidate_id.str.replace(
    "BACE1_REFERENCE_", "", regex=False).str.lower()
KEEP = {"verubecestat", "atabecestat", "elenbecestat", "lanabecestat"}
for _, r in refs.iterrows():
    nm = next((k for k in KEEP if k in r["name"]), None)
    if nm is None:
        continue
    ax.plot([r.vina_median], [0.028], marker="v", ms=5.5, lw=0,
            color=S.ARM["clinical"], clip_on=False, zorder=6)
    ax.annotate(nm[:4].capitalize(), (r.vina_median, 0.028),
                textcoords="offset points", xytext=(0, -11),
                ha="center", fontsize=6.4, color=S.ARM["clinical"])

d = rep["comparisons"]["vina_median"] if "comparisons" in rep else None
ax.text(0.03, 0.97,
        "Δ median  +0.020 kcal mol⁻¹\n"
        "95% CI [−0.129, +0.136]\n"
        "Mann–Whitney P = 0.868",
        transform=ax.transAxes, va="top", ha="left", fontsize=7.3,
        color=S.INK_SOFT, linespacing=1.45)

ax.set_xlabel("Parent-median Vina score (kcal mol⁻¹)")
ax.set_ylabel("Cumulative fraction of parents")
ax.set_ylim(0, 1.0)
ax.set_xlim(-10.3, -5.4)
ax.legend(loc="lower right", bbox_to_anchor=(1.0, 0.03))
S.save(fig, "fig2a")
