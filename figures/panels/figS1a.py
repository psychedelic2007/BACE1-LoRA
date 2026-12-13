#!/usr/bin/env python3
"""Extended Data Fig. 1a - adaptation training curve.

Training and validation target-token loss over ten epochs. Epoch 0 is the
pretrained model evaluated on the same validation split without any adapter
(1.205), so the curve starts from the quantity the adaptation has to improve
on; validation loss ends at 0.438 and the final epoch is the selected
checkpoint.

Validation loss is still falling at epoch 10 and never turns up, so the
checkpoint is the last epoch rather than an early-stopped one. Training and
validation stay close throughout, which is what 811,008 trainable parameters
(0.64% of 127,421,184) on 2,421 molecules should look like.
"""
import json
import os

import matplotlib.pyplot as plt
import numpy as np

import panelstyle as S

S.apply_style()
h = json.load(open(os.path.join(S.DATA, "training_history.json")))
PRETRAINED_VAL = 1.204857576836321          # training_report.json

ep = [0] + [e["epoch"] for e in h]
val = [PRETRAINED_VAL] + [e["val_target_token_loss"] for e in h]
tr = [np.nan] + [e["train_target_token_loss"] for e in h]

fig, ax = plt.subplots(figsize=(3.5, 2.6))
ax.plot(ep, tr, color=S.INK_MUTED, lw=1.8, marker="o", ms=3.4,
        label="Training")
ax.plot(ep, val, color=S.ARM["adapted"], lw=2.2, marker="o", ms=4,
        label="Validation")

ax.scatter([0], [PRETRAINED_VAL], s=46, facecolor=S.SURFACE,
           edgecolor=S.ARM["unadapted"], linewidth=1.6, zorder=7)
ax.annotate(f"pretrained\n{PRETRAINED_VAL:.3f}", (0, PRETRAINED_VAL),
            textcoords="offset points", xytext=(8, -2), fontsize=7,
            color=S.ARM["unadapted"], va="top", linespacing=1.3)
ax.annotate(f"selected checkpoint\n{val[-1]:.3f}", (ep[-1], val[-1]),
            textcoords="offset points", xytext=(-4, 14), ha="right",
            fontsize=7, color=S.ARM["adapted"], linespacing=1.3)

ax.set_xlabel("Epoch")
ax.set_ylabel("Target-token loss")
ax.set_xticks(range(0, 11, 2))
ax.set_xlim(-0.4, 10.6)
ax.set_ylim(0.35, 1.3)
ax.legend(loc="upper right", bbox_to_anchor=(1.0, 0.86))
S.save(fig, "figS1a")
