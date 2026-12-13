#!/usr/bin/env python3
"""Milestone 4: train one protein-conditioned LoRA adapter for BACE1 DrugGPT.

Data:  bace1_milestone2/bace1_train.csv and bace1_val.csv
Model: liyuesen/druggpt (same as Milestone 3 baseline)
Prompt: <|startoftext|><P>{BACE1 protein}<L>{SMILES}<|endoftext|>
Loss:  only SMILES tokens and the following EOS; protein prompt ignored in loss.

Validation is for checkpoint selection ONLY. Test compounds are never used for
learning or model selection. Do not interpret validation LM loss as binding evidence.

Defaults: rank=8, alpha=16, dropout=0.05, epochs=3, lr=1e-4,
          batch-size=1, grad-accum=8, patience=2, seed=42.

Examples:
    python train_bace1_druggpt_lora.py --data-dir bace1_milestone2 --baseline-dir bace1_milestone3 --check-only
    python train_bace1_druggpt_lora.py --data-dir bace1_milestone2 --baseline-dir bace1_milestone3 --outdir bace1_milestone4
    python train_bace1_druggpt_lora.py --data-dir bace1_milestone2 --baseline-dir bace1_milestone3 --outdir bace1_milestone4 --epochs 1 --max-train-examples 64 --max-val-examples 32

Dependencies: pandas torch transformers>=4.44,<5 peft accelerate and the Milestone 3
baseline script in the same directory (for exact BACE1 sequence / split integrity).
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import os
import platform
import random
from contextlib import nullcontext
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

import run_bace1_druggpt_baseline as baseline

VERSION = "1.0.0"
PROMPT_TEMPLATE = "<|startoftext|><P>{protein_sequence}<L>"


def hash_file(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def read_csv_split(path):
    df = pd.read_csv(path, low_memory=False)
    if "canonical_smiles" not in df.columns:
        raise ValueError(f"Required canonical_smiles column not found: {path}")
    if df.canonical_smiles.isna().any():
        raise ValueError(f"Missing SMILES in {path}")
    smiles = df.canonical_smiles.astype(str).tolist()
    if len(set(smiles)) != len(smiles):
        raise ValueError(f"Duplicate canonical SMILES inside {path}")
    if not smiles:
        raise ValueError(f"No molecules found: {path}")
    return smiles


def load_baseline_protocol(args, seq):
    path = args.baseline_dir / "generation_protocol.json"
    if not path.exists():
        raise FileNotFoundError(
            f"Expected Milestone 3 generation protocol: {path}. "
            "Using the baseline protocol is required to keep the same checkpoint/protein."
        )
    info = json.loads(path.read_text(encoding="utf-8"))
    if info.get("adapter") is not None:
        raise ValueError("The supplied baseline protocol already has an adapter.")
    if info.get("model") != args.model:
        raise ValueError(f"Baseline model {info.get('model')!r} != requested {args.model!r}.")
    if info.get("protein_sha256") != hashlib.sha256(seq.encode()).hexdigest():
        raise ValueError("BACE1 sequence differs from the saved baseline; use --fasta with the same sequence.")
    if info.get("prompt_template") != PROMPT_TEMPLATE:
        raise ValueError("Baseline prompt format differs; cannot silently change it.")
    return info, path


def tokenize_ligands(tokenizer, prompt, smiles, ctx_len, partition):
    prefix_ids = tokenizer.encode(prompt, add_special_tokens=False)
    if not prefix_ids:
        raise ValueError("The protein prompt produced no tokens.")
    if tokenizer.eos_token_id is None:
        raise ValueError("Tokenizer eos_token_id is missing.")
    kept, dropped = [], []
    for smi in smiles:
        lig_ids = tokenizer.encode(smi, add_special_tokens=False)
        # Train the model to stop after SMILES. Never truncate a ligand to fit.
        full = prefix_ids + lig_ids + [tokenizer.eos_token_id]
        if not lig_ids:
            dropped.append((partition, smi, "empty_tokenized_smiles", 0))
            continue
        if len(full) > ctx_len:
            dropped.append((partition, smi, "exceeds_model_context", len(full)))
            continue
        # The model itself shifts labels internally. The final prompt token
        # predicts the first ligand token; prompt positions are masked.
        labels = [-100] * len(prefix_ids) + lig_ids + [tokenizer.eos_token_id]
        kept.append({"input_ids": full, "labels": labels, "target_tokens": len(lig_ids) + 1})
    if not kept:
        raise ValueError(f"No {partition} molecules fit within {ctx_len} model tokens")
    return kept, dropped, len(prefix_ids)


def collator(pad_id):
    import torch
    def combine(items):
        longest = max(len(r["input_ids"]) for r in items)
        input_ids, masks, labels = [], [], []
        for row in items:
            n = longest - len(row["input_ids"])
            input_ids.append(row["input_ids"] + [pad_id] * n)
            labels.append(row["labels"] + [-100] * n)
            masks.append([1] * len(row["input_ids"]) + [0] * n)
        return {"input_ids": torch.tensor(input_ids, dtype=torch.long),
                "attention_mask": torch.tensor(masks, dtype=torch.long),
                "labels": torch.tensor(labels, dtype=torch.long)}
    return combine


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data-dir", type=Path, default=Path("bace1_milestone2"))
    p.add_argument("--baseline-dir", type=Path, default=Path("bace1_milestone3"))
    p.add_argument("--outdir", type=Path, default=Path("bace1_milestone4"))
    p.add_argument("--model", default="liyuesen/druggpt")
    p.add_argument("--fasta", type=Path, default=None, help="Optional, must match baseline sequence")
    p.add_argument("--check-only", action="store_true", help="Check splits/protocol without loading model")
    p.add_argument("--epochs", type=int, default=3)
    p.add_argument("--batch-size", type=int, default=1)
    p.add_argument("--grad-accum", type=int, default=8)
    p.add_argument("--lr", type=float, default=1e-4)
    p.add_argument("--weight-decay", type=float, default=0.01)
    p.add_argument("--rank", type=int, default=8)
    p.add_argument("--lora-alpha", type=int, default=16)
    p.add_argument("--dropout", type=float, default=0.05)
    p.add_argument("--patience", type=int, default=2)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--device", choices=("auto", "cpu", "cuda", "mps"), default="auto")
    p.add_argument("--precision", choices=("auto", "fp32", "fp16", "bf16"), default="auto")
    p.add_argument("--max-train-examples", type=int, default=None,
                   help="Debug only; omit in final experiment")
    p.add_argument("--max-val-examples", type=int, default=None,
                   help="Debug only; omit in final experiment")
    a = p.parse_args()
    if a.epochs < 1 or a.batch_size < 1 or a.grad_accum < 1 or a.rank < 1 or a.patience < 1:
        p.error("epochs, batch size, grad accumulation, LoRA rank and patience must be positive")
    if a.lr <= 0 or not 0 <= a.dropout < 1 or a.weight_decay < 0 or a.lora_alpha < 1:
        p.error("Invalid training hyperparameters")
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
    a.outdir.mkdir(parents=True, exist_ok=True)
    split_info = baseline.read_splits(a.data_dir)[1]
    train_path = a.data_dir / "bace1_train.csv"
    val_path = a.data_dir / "bace1_val.csv"
    test_path = a.data_dir / "bace1_test.csv"
    train_smiles = read_csv_split(train_path)
    val_smiles = read_csv_split(val_path)
    seq, seq_source = baseline.get_protein(a.fasta)
    original_protocol, original_path = load_baseline_protocol(a, seq)
    if not a.check_only:
        if a.max_train_examples is not None:
            train_smiles = train_smiles[:a.max_train_examples]
        if a.max_val_examples is not None:
            val_smiles = val_smiles[:a.max_val_examples]
    if not train_smiles or not val_smiles:
        raise ValueError("Training/validation split empty")

    report = {
        "script_version": VERSION, "created_utc": datetime.now(timezone.utc).isoformat(),
        "baseline_protocol_path": str(original_path.resolve()),
        "baseline_protocol_sha256": hash_file(original_path),
        "model": a.model, "protein_source": seq_source, "protein_sha256": hashlib.sha256(seq.encode()).hexdigest(),
        "protein_length": len(seq), "prompt_template": PROMPT_TEMPLATE,
        "split_integrity": split_info,
        "input_files_sha256": {k: hash_file(pth) for k, pth in
                               [("train", train_path), ("val", val_path), ("test", test_path)]},
        "examples_selected": {"train": len(train_smiles), "validation": len(val_smiles)},
        "debug_subset": bool(a.max_train_examples is not None or a.max_val_examples is not None),
        "hyperparameters": {"epochs": a.epochs, "batch_size": a.batch_size,
                            "grad_accum": a.grad_accum, "lr": a.lr,
                            "weight_decay": a.weight_decay, "rank": a.rank,
                            "lora_alpha": a.lora_alpha, "dropout": a.dropout,
                            "patience": a.patience, "seed": a.seed, "precision": a.precision},
        "runtime": {"python": platform.python_version()},
        "original_baseline_metrics": str((a.baseline_dir / "baseline_metrics.json").resolve())
    }
    if a.check_only:
        (a.outdir / "milestone4_preflight.json").write_text(json.dumps(report, indent=2))
        print("Split integrity: PASS", split_info["rows"])
        print("Baseline checkpoint and protein sequence: MATCH")
        print("Training/validation compounds:", len(train_smiles), len(val_smiles))
        print("Saved:", a.outdir / "milestone4_preflight.json")
        return

    try:
        import torch
        import transformers
        import peft
        from peft import LoraConfig, TaskType, get_peft_model
        from torch.utils.data import DataLoader
        from transformers import AutoTokenizer, AutoModelForCausalLM
    except ImportError as e:
        raise SystemExit("Install missing packages: python -m pip install 'transformers>=4.44,<5' peft accelerate torch") from e

    random.seed(a.seed)
    torch.manual_seed(a.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(a.seed)
    if a.device == "auto":
        device = "cuda" if torch.cuda.is_available() else (
            "mps" if hasattr(torch.backends, "mps") and torch.backends.mps.is_available() else "cpu")
    else:
        device = a.device
    if device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("--device cuda requested but CUDA is unavailable")
    if device == "mps" and not (hasattr(torch.backends, "mps") and torch.backends.mps.is_available()):
        raise RuntimeError("--device mps requested but Apple Metal acceleration is unavailable")
    if device == "cpu":
        print("WARNING: CPU training of GPT-2 over 2,421 sequences may be very slow.", flush=True)

    precision = a.precision
    if precision == "auto":
        precision = "bf16" if device == "cuda" and torch.cuda.is_bf16_supported() else (
            "fp16" if device == "cuda" else "fp32")
    if precision in ("fp16", "bf16") and device != "cuda":
        raise ValueError("fp16/bf16 training is only enabled on CUDA by this script")
    if precision == "bf16" and not torch.cuda.is_bf16_supported():
        raise ValueError("This CUDA GPU does not support bf16")
    print("Device:", device, "precision:", precision, "model:", a.model, flush=True)

    tok = AutoTokenizer.from_pretrained(a.model, trust_remote_code=False)
    if tok.eos_token_id is None:
        raise ValueError("Pretrained tokenizer has no eos_token_id")
    model = AutoModelForCausalLM.from_pretrained(a.model, trust_remote_code=False)
    if getattr(model.config, "model_type", None) != "gpt2":
        raise RuntimeError("This script targets the official GPT-2 DrugGPT checkpoint")
    if len(tok) != model.get_input_embeddings().num_embeddings:
        raise RuntimeError("Tokenizer/model vocabulary mismatch; would require embedding changes")
    n_ctx = getattr(model.config, "n_positions", None) or getattr(model.config, "max_position_embeddings", 1024)
    prompt = PROMPT_TEMPLATE.format(protein_sequence=seq)
    train_data, rejected_train, n_prefix = tokenize_ligands(tok, prompt, train_smiles, n_ctx, "train")
    val_data, rejected_val, _ = tokenize_ligands(tok, prompt, val_smiles, n_ctx, "validation")
    rejected = rejected_train + rejected_val
    drop_path = a.outdir / "excluded_overlength_smiles.csv"
    with drop_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["split", "canonical_smiles", "reason", "tokenized_length"])
        writer.writerows(rejected)
    if len(rejected_train) > 0.05 * len(train_smiles) or len(rejected_val) > 0.05 * len(val_smiles):
        raise RuntimeError("More than 5% of a partition exceeds model context. "
                           f"See {drop_path}; do not silently truncate SMILES.")
    print("Protein prompt tokens:", n_prefix, "context:", n_ctx,
          "kept train/val:", len(train_data), len(val_data),
          "overlength skipped:", len(rejected), flush=True)
    # The tokenizer may lack pad_token_id; use EOS as padding but mask the
    # padding attention and set padding labels to -100. No token is added.
    pad_id = tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id
    g = torch.Generator()
    g.manual_seed(a.seed)
    tloader = DataLoader(train_data, batch_size=a.batch_size, shuffle=True,
                         generator=g, collate_fn=collator(pad_id), num_workers=0)
    vloader = DataLoader(val_data, batch_size=a.batch_size, shuffle=False,
                         collate_fn=collator(pad_id), num_workers=0)

    # Baseline held-out cross-entropy is measured using precisely the same
    # masked targets as the adapted model. No test labels are evaluated here.
    model.config.use_cache = False
    model.to(device)
    model.eval()
    pretrain_val_sum, pretrain_val_tokens = 0.0, 0
    with torch.inference_mode():
        for vb in vloader:
            vb = {k: v.to(device) for k, v in vb.items()}
            count = int((vb["labels"] != -100).sum().item())
            use_amp = precision in ("fp16", "bf16")
            ctx = (torch.autocast("cuda", dtype=torch.bfloat16 if precision == "bf16" else torch.float16)
                   if use_amp else nullcontext())
            with ctx:
                vloss = model(**vb).loss
            pretrain_val_sum += float(vloss.detach().float().item()) * count
            pretrain_val_tokens += count
    pretrained_val = pretrain_val_sum / max(1, pretrain_val_tokens)
    report["pretrained_validation_target_token_loss"] = pretrained_val
    print("Pretrained DrugGPT held-out validation loss:", round(pretrained_val, 5), flush=True)

    # GPT-2 uses Conv1D (fan-in, fan-out). PEFT must transpose accordingly.
    lora_cfg = LoraConfig(task_type=TaskType.CAUSAL_LM, r=a.rank,
                          lora_alpha=a.lora_alpha, lora_dropout=a.dropout,
                          target_modules=["c_attn", "c_proj"],
                          fan_in_fan_out=True, bias="none")
    model = get_peft_model(model, lora_cfg)
    if hasattr(model, "gradient_checkpointing_enable"):
        try:
            model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        except TypeError:
            model.gradient_checkpointing_enable()
    if hasattr(model, "enable_input_require_grads"):
        model.enable_input_require_grads()
    model.to(device)
    n_trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    n_all = sum(p.numel() for p in model.parameters())
    if n_trainable == 0 or n_trainable >= n_all:
        raise RuntimeError("LoRA did not isolate a subset of trainable parameters")
    report.update({"runtime": {"python": platform.python_version(), "torch": torch.__version__,
                               "transformers": transformers.__version__, "peft": peft.__version__,
                               "device": device, "precision": precision},
                   "context_length": n_ctx, "prompt_tokens": n_prefix,
                   "usable_examples": {"train": len(train_data), "validation": len(val_data)},
                   "skipped_overlength": len(rejected),
                   "trainable_parameters": n_trainable, "total_parameters": n_all})
    (a.outdir / "training_config.json").write_text(json.dumps(report, indent=2))
    print(f"LoRA trainable parameters: {n_trainable:,}/{n_all:,} ({100*n_trainable/n_all:.2f}%)", flush=True)

    opt = torch.optim.AdamW((p for p in model.parameters() if p.requires_grad),
                            lr=a.lr, weight_decay=a.weight_decay)
    use_scaler = precision == "fp16"
    scaler = torch.amp.GradScaler("cuda", enabled=use_scaler)
    amp_ctx = lambda: (torch.autocast("cuda", dtype=torch.bfloat16 if precision == "bf16" else torch.float16)
                       if precision in ("fp16", "bf16") else nullcontext())
    best = float("inf")
    best_epoch = None
    epochs_no_improve = 0
    history = []
    out_adapter = a.outdir / "adapter"
    opt.zero_grad(set_to_none=True)

    for epoch in range(1, a.epochs + 1):
        model.train()
        train_weighted_loss = 0.0
        train_tokens = 0
        n_batches = len(tloader)
        for j, batch in enumerate(tloader):
            batch = {k: v.to(device) for k, v in batch.items()}
            count = int((batch["labels"] != -100).sum().item())
            with amp_ctx():
                output = model(**batch)
                loss = output.loss
            if not bool(torch.isfinite(loss)):
                raise RuntimeError(f"Non-finite loss at epoch {epoch} batch {j+1}")
            train_weighted_loss += float(loss.detach().float().item()) * count
            train_tokens += count
            chunk_len = min(a.grad_accum, n_batches - (j // a.grad_accum) * a.grad_accum)
            scaled_loss = loss / chunk_len
            if use_scaler:
                scaler.scale(scaled_loss).backward()
            else:
                scaled_loss.backward()
            if (j + 1) % a.grad_accum == 0 or j + 1 == n_batches:
                if use_scaler:
                    scaler.unscale_(opt)
                torch.nn.utils.clip_grad_norm_((p for p in model.parameters() if p.requires_grad), 1.0)
                if use_scaler:
                    scaler.step(opt)
                    scaler.update()
                else:
                    opt.step()
                opt.zero_grad(set_to_none=True)
            if (j + 1) % max(1, n_batches // 10) == 0:
                print(f"Epoch {epoch}/{a.epochs} progress {j+1}/{n_batches}", flush=True)
        model.eval()
        val_weighted_loss = 0.0
        val_tokens = 0
        with torch.inference_mode():
            for batch in vloader:
                batch = {k: v.to(device) for k, v in batch.items()}
                count = int((batch["labels"] != -100).sum().item())
                with amp_ctx():
                    val_loss = model(**batch).loss
                val_weighted_loss += float(val_loss.detach().float().item()) * count
                val_tokens += count
        train_mean = train_weighted_loss / max(1, train_tokens)
        val_mean = val_weighted_loss / max(1, val_tokens)
        improved = val_mean < best - 1e-5
        hist = {"epoch": epoch, "train_target_token_loss": train_mean,
                "val_target_token_loss": val_mean,
                "train_perplexity": math.exp(min(train_mean, 30)),
                "val_perplexity": math.exp(min(val_mean, 30)), "best_so_far": improved}
        history.append(hist)
        print(json.dumps(hist), flush=True)
        (a.outdir / "training_history.json").write_text(json.dumps(history, indent=2))
        if improved:
            best = val_mean
            best_epoch = epoch
            epochs_no_improve = 0
            out_adapter.mkdir(parents=True, exist_ok=True)
            model.save_pretrained(out_adapter, safe_serialization=True)
            tok.save_pretrained(a.outdir / "tokenizer_snapshot")
        else:
            epochs_no_improve += 1
            if epochs_no_improve >= a.patience:
                print("Early stopping: no validation improvement", flush=True)
                break

    report.update({"finished_utc": datetime.now(timezone.utc).isoformat(),
                   "best_epoch": best_epoch, "best_validation_target_token_loss": best,
                   "epochs_completed": len(history), "adapter_dir": str(out_adapter.resolve()),
                   "validation_loss_improvement_vs_pretrained": pretrained_val - best})
    (a.outdir / "training_report.json").write_text(json.dumps(report, indent=2))
    if best_epoch is None or not (out_adapter / "adapter_config.json").is_file():
        raise RuntimeError("No valid adapter checkpoint was saved")
    print("=== Milestone 4 LoRA training complete ===")
    print("Best epoch:", best_epoch, "validation loss:", round(best, 5),
          "pretrained validation loss:", round(pretrained_val, 5))
    print("Adapter:", out_adapter)
    print("Report:", a.outdir / "training_report.json")
    print("Next: use run_bace1_druggpt_baseline.py with --adapter", out_adapter,
          "and EXACTLY the same sampling settings as Milestone 3 baseline.")


if __name__ == "__main__":
    main()
